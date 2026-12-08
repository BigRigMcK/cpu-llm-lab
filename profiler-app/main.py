import os
import re
import time
import json
import uuid
import shlex
import socket
import asyncio
import sqlite3
import platform
import base64
from pathlib import Path
from typing import Optional, List, Dict, Any

import httpx
import docker
from docker.errors import NotFound, APIError
from fastapi import FastAPI, HTTPException, Request, Query
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, AliasChoices
from huggingface_hub import HfApi, hf_hub_download

# =============================================================================
# CONFIGURATION & CONSTANTS
# =============================================================================
ROLE = os.getenv("ROLE", "central")
NODE_NAME = os.getenv("NODE_NAME", socket.gethostname())
NODE_HOST_IP = os.getenv("NODE_HOST_IP", "127.0.0.1")
PROFILER_PORT = int(os.getenv("PROFILER_PORT", "8090"))
HF_TOKEN = os.getenv("HF_TOKEN") or None

MODELS_DIR = Path(os.getenv("MODELS_DIR", "/models"))
COMPANIONS_DIR = MODELS_DIR / "companions"
DATA_DIR = Path(os.getenv("DATA_DIR", "/data"))
DB_PATH = DATA_DIR / "cluster_lab.db"


def resolve_host_models_path() -> str:
    env_path = os.getenv("HOST_MODELS_PATH", "").strip()
    if env_path.startswith("/"):
        return env_path
    try:
        client = docker.from_env()
        me = client.containers.get(socket.gethostname())
        for m in me.attrs.get("Mounts", []):
            if m.get("Destination") == "/models" and m.get("Source", "").startswith("/"):
                return m["Source"]
    except Exception:
        pass
    return str(MODELS_DIR.resolve())


HOST_MODELS_PATH = resolve_host_models_path()
LLAMA_IMAGE = os.getenv("LLAMA_IMAGE", "ghcr.io/ggml-org/llama.cpp:server")
SD_IMAGE = os.getenv("SD_IMAGE", "cpu-llm-lab-sd-server:latest")

MODELS_DIR.mkdir(parents=True, exist_ok=True)
COMPANIONS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

MODALITY_PIPELINES = {
    "chat": ["text-generation"],
    "image": ["text-to-image", "image-to-image", "image-text-to-image"],
    "video": ["video-text-to-text", "text-to-video", "image-to-video"],
}

COMPANION_RECIPES = {
    "z-image": {
        "vae": ("Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors", "ae.safetensors"),
        "llm": ("unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
        "defaults": {"steps": 8, "cfg_scale": 1.0, "sampling_method": "euler", "scheduler": "", "strength": 0.65},
    },
    "flux2": {
        "vae": ("Comfy-Org/flux2-dev", "split_files/vae/flux2-vae.safetensors", "flux2-vae.safetensors"),
        "llm": ("unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
        "defaults": {"steps": 4, "cfg_scale": 1.0, "sampling_method": "euler", "scheduler": "", "strength": 0.65},
    },
    "flux1": {
        "vae": ("bullerwins/FLUX.1-schnell-GGUF", "ae.safetensors", "ae.safetensors"),
        "clip_l": ("comfyanonymous/flux_text_encoders", "clip_l.safetensors", "clip_l.safetensors"),
        "t5xxl": ("city96/t5-v1_1-xxl-encoder-gguf", "t5-v1_1-xxl-encoder-Q4_K_M.gguf", "t5-v1_1-xxl-encoder-Q4_K_M.gguf"),
        "defaults": {"steps": 20, "cfg_scale": 1.0, "sampling_method": "euler", "scheduler": "", "strength": 0.65},
    },
    "qwen-image": {
        "vae": ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors", "qwen_image_vae.safetensors"),
        "llm": ("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf", "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"),
        "defaults": {"steps": 8, "cfg_scale": 1.0, "sampling_method": "euler", "scheduler": "", "strength": 0.65},
    },
    "krea2": {
        "vae": ("Comfy-Org/Krea-2", "vae/qwen_image_vae.safetensors", "qwen_image_vae.safetensors"),
        "llm": ("unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
        "defaults": {"steps": 8, "cfg_scale": 1.0, "sampling_method": "euler", "scheduler": "", "strength": 0.65},
    },
}

DEFAULT_SD_SETTINGS = {
    "steps": 20,
    "cfg_scale": 4.5,
    "sampling_method": "euler",
    "scheduler": "",
    "strength": 0.65,
}

app = FastAPI(title="CPU LLM & Diffusion Cluster Lab")
if Path("static").exists():
    app.mount("/static", StaticFiles(directory="static"), name="static")

try:
    docker_client = docker.from_env()
except Exception:
    docker_client = None


# =============================================================================
# DATABASE INITIALIZATION & MIGRATIONS
# =============================================================================
def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS nodes (
            name TEXT PRIMARY KEY,
            host_ip TEXT NOT NULL,
            agent_url TEXT NOT NULL,
            role TEXT DEFAULT 'worker',
            last_seen REAL
        );

        CREATE TABLE IF NOT EXISTS model_registry (
            alias TEXT PRIMARY KEY,
            node_name TEXT NOT NULL,
            container_name TEXT NOT NULL,
            port INTEGER NOT NULL,
            engine TEXT DEFAULT 'llama',
            modality TEXT DEFAULT 'chat',
            model_file TEXT NOT NULL,
            extra_args TEXT DEFAULT '{}',
            created_at REAL
        );

        CREATE TABLE IF NOT EXISTS telemetry_runs (
            id TEXT PRIMARY KEY,
            timestamp REAL,
            node_name TEXT,
            model_alias TEXT,
            modality TEXT DEFAULT 'chat',
            prompt_tokens INTEGER DEFAULT 0,
            completion_tokens INTEGER DEFAULT 0,
            ttft_ms REAL DEFAULT 0,
            total_ms REAL DEFAULT 0,
            tokens_per_sec REAL DEFAULT 0,
            status TEXT DEFAULT 'ok',
            error_detail TEXT
        );
        """
    )

    migrations = {
        "nodes": {"last_seen": "REAL", "role": "TEXT DEFAULT 'worker'"},
        "model_registry": {"engine": "TEXT DEFAULT 'llama'", "modality": "TEXT DEFAULT 'chat'", "extra_args": "TEXT DEFAULT '{}'"},
        "telemetry_runs": {"modality": "TEXT DEFAULT 'chat'", "error_detail": "TEXT"},
    }
    for table, cols in migrations.items():
        existing = {row[1] for row in cur.execute(f"PRAGMA table_info({table})").fetchall()}
        for col_name, col_type in cols.items():
            if col_name not in existing:
                cur.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_type}")

    local_url = f"http://{NODE_HOST_IP}:{PROFILER_PORT}"
    cur.execute(
        """
        INSERT INTO nodes (name, host_ip, agent_url, role, last_seen)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(name) DO UPDATE SET
            host_ip=excluded.host_ip,
            agent_url=excluded.agent_url,
            role=excluded.role,
            last_seen=excluded.last_seen
        """,
        (NODE_NAME, NODE_HOST_IP, local_url, ROLE, time.time()),
    )
    conn.commit()
    conn.close()


init_db()


def get_registered_extra_args(alias: str) -> Dict[str, Any]:
    conn = get_db()
    row = conn.execute("SELECT extra_args FROM model_registry WHERE alias = ?", (alias,)).fetchone()
    conn.close()
    if not row or not row["extra_args"]:
        return {}
    try:
        parsed = json.loads(row["extra_args"])
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


# =============================================================================
# HARDWARE PROFILER (/proc & /sys)
# =============================================================================
def read_proc_file(rel_path: str) -> str:
    host_p = Path("/host") / rel_path
    sys_p = Path("/") / rel_path
    target = host_p if host_p.exists() else sys_p
    return target.read_text(errors="ignore") if target.exists() else ""


def inspect_local_hardware() -> Dict[str, Any]:
    cpuinfo = read_proc_file("proc/cpuinfo")
    meminfo = read_proc_file("proc/meminfo")

    model_match = re.search(r"model name\s*:\s*(.+)", cpuinfo)
    cpu_model = model_match.group(1).strip() if model_match else platform.processor()

    logical_cores = len(re.findall(r"^processor\s*:", cpuinfo, re.M)) or (os.cpu_count() or 4)
    phys_ids = set(re.findall(r"^physical id\s*:\s*(\d+)", cpuinfo, re.M))
    cores_per_socket_m = re.search(r"^cpu cores\s*:\s*(\d+)", cpuinfo, re.M)
    if phys_ids and cores_per_socket_m:
        physical_cores = len(phys_ids) * int(cores_per_socket_m.group(1))
    else:
        physical_cores = max(1, logical_cores // 2)

    flags_m = re.search(r"^flags\s*:\s*(.+)", cpuinfo, re.M)
    raw_flags = set(flags_m.group(1).split()) if flags_m else set()
    simd_flags = [f.upper() for f in ("avx", "avx2", "avx512f", "avx512_vnni", "amx_bf16") if f in raw_flags]

    numa_nodes = 1
    numa_dir = Path("/host/sys/devices/system/node")
    if not numa_dir.exists():
        numa_dir = Path("/sys/devices/system/node")
    if numa_dir.exists():
        nodes = [d for d in numa_dir.iterdir() if d.is_dir() and re.match(r"^node\d+$", d.name)]
        numa_nodes = max(1, len(nodes))

    mem_total_m = re.search(r"MemTotal:\s*(\d+)\s*kB", meminfo)
    mem_avail_m = re.search(r"MemAvailable:\s*(\d+)\s*kB", meminfo)
    total_ram_gb = round(int(mem_total_m.group(1)) / (1024 ** 2), 2) if mem_total_m else 16.0
    avail_ram_gb = round(int(mem_avail_m.group(1)) / (1024 ** 2), 2) if mem_avail_m else total_ram_gb

    if "AVX512F" in simd_flags:
        rec_quant = "Q4_K_M / Q8_0 (AVX-512 fast)"
    elif "AVX2" in simd_flags:
        rec_quant = "Q4_K_M (AVX2 optimal)"
    else:
        rec_quant = "Q4_0 (Legacy SIMD)"

    local_models = []
    for p in sorted(MODELS_DIR.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".gguf", ".safetensors", ".ckpt"):
            rel = str(p.relative_to(MODELS_DIR))
            size_gb = round(p.stat().st_size / (1024 ** 3), 2)
            is_companion = rel.startswith("companions/") or "mmproj" in p.name.lower()
            is_diffusion = is_diffusion_name(rel)
            family = detect_diffusion_family(rel) if (is_diffusion and not is_companion) else None
            sd_defaults = (
                COMPANION_RECIPES.get(family, {}).get("defaults", DEFAULT_SD_SETTINGS)
                if (is_diffusion and not is_companion)
                else None
            )
            local_models.append({
                "filename": rel,
                "file": rel,
                "size_gb": size_gb,
                "is_companion": is_companion,
                "engine": "sd" if (is_diffusion and not is_companion) else "llama",
                "diffusion_family": family,
                "sd_defaults": sd_defaults,
            })

    return {
        "node_name": NODE_NAME,
        "host_ip": NODE_HOST_IP,
        "role": ROLE,
        "cpu_model": cpu_model,
        "physical_cores": physical_cores,
        "logical_cores": logical_cores,
        "numa_nodes": numa_nodes,
        "simd_flags": simd_flags,
        "total_ram_gb": total_ram_gb,
        "avail_ram_gb": avail_ram_gb,
        "recommended_threads": physical_cores,
        "recommended_quant": rec_quant,
        "suggested_flags": f"--threads {physical_cores} --ctx-size 32000 --batch-size 512",
        "diffusion_presets": {
            fam: recipe.get("defaults", DEFAULT_SD_SETTINGS)
            for fam, recipe in COMPANION_RECIPES.items()
        },
        "local_models": local_models,
    }


# =============================================================================
# DIFFUSION ARCHITECTURE DETECTION & COMPANION FETCHING
# =============================================================================
def detect_diffusion_family(name_hint: str) -> Optional[str]:
    low = name_hint.lower()
    if re.search(r"krea[-_ ]?2", low) or "krea" in low:
        return "krea2"
    if "lusty" in low:
        return "flux1"
    if "z-image" in low or "z_image" in low:
        return "z-image"
    if "flux.2" in low or "flux2" in low or "flux-2" in low:
        return "flux2"
    if "flux" in low or "chroma" in low:
        return "flux1"
    if "qwen-image" in low or "qwen_image" in low:
        return "qwen-image"
    return None


DIFFUSION_KEYS = ("flux", "z-image", "z_image", "sdxl", "sd3", "qwen-image", "qwen_image", "chroma", "wan", "krea", "lusty")


def is_diffusion_name(rel: str) -> bool:
    return Path(rel).suffix.lower() in (".safetensors", ".ckpt") or any(k in rel.lower() for k in DIFFUSION_KEYS)


def ensure_diffusion_companions(family: str) -> Dict[str, str]:
    recipe = COMPANION_RECIPES.get(family, {})
    resolved: Dict[str, str] = {}
    for slot, spec in recipe.items():
        if slot == "defaults":
            continue
        repo_id, repo_filename, local_name = spec
        dest = COMPANIONS_DIR / local_name
        if not dest.exists() or dest.stat().st_size == 0:
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=repo_filename,
                local_dir=str(COMPANIONS_DIR),
                token=HF_TOKEN,
            )
            dl_path = Path(downloaded)
            if dl_path.resolve() != dest.resolve():
                dl_path.replace(dest)
        resolved[slot] = f"/models/companions/{local_name}"
    return resolved


# =============================================================================
# LOCAL NODE ENDPOINTS
# =============================================================================
@app.get("/api/local/hardware")
async def api_local_hardware():
    return inspect_local_hardware()


@app.get("/api/local/containers")
async def api_local_containers():
    if not docker_client:
        return []
    out = []
    for c in docker_client.containers.list(all=True):
        labels = c.labels or {}
        if labels.get("cpu_lab.managed") != "true" and not c.name.startswith(("llama-", "sd-")):
            continue
        try:
            image_tag = c.image.tags[0] if (c.image and c.image.tags) else "untagged"
        except Exception:
            image_tag = "pruned"
        ports = c.attrs.get("NetworkSettings", {}).get("Ports") or {}
        host_port = None
        for _, mappings in ports.items():
            if mappings:
                host_port = int(mappings[0].get("HostPort", 0))
                break
        out.append({
            "id": c.short_id,
            "name": c.name,
            "status": c.status,
            "image": image_tag,
            "host_port": host_port,
            "engine": labels.get("cpu_lab.engine", "sd" if c.name.startswith("sd-") else "llama"),
            "alias": labels.get("cpu_lab.alias", c.name),
            "model_file": labels.get("cpu_lab.model_file", ""),
            "sd_config": labels.get("cpu_lab.sd_config", ""),
        })
    return out


class DownloadRequest(BaseModel):
    repo_id: str
    filename: str
    modality: str = "chat"


@app.post("/api/local/download")
async def api_local_download(req: DownloadRequest):
    def _do_download():
        dest_path = MODELS_DIR / req.filename
        if not dest_path.exists():
            hf_hub_download(
                repo_id=req.repo_id,
                filename=req.filename,
                local_dir=str(MODELS_DIR),
                token=HF_TOKEN,
            )
        companions = {}
        if req.modality == "image":
            fam = detect_diffusion_family(f"{req.repo_id}/{req.filename}")
            if fam:
                companions = ensure_diffusion_companions(fam)
        else:
            try:
                api = HfApi(token=HF_TOKEN)
                files = api.list_repo_files(req.repo_id)
                mmproj = next((f for f in files if "mmproj" in f.lower() and f.endswith(".gguf")), None)
                if mmproj and not (MODELS_DIR / mmproj).exists():
                    hf_hub_download(
                        repo_id=req.repo_id,
                        filename=mmproj,
                        local_dir=str(MODELS_DIR),
                        token=HF_TOKEN,
                    )
                    companions["mmproj"] = f"/models/{mmproj}"
            except Exception:
                pass
        return {"status": "downloaded", "file": req.filename, "companions": companions}

    return await asyncio.to_thread(_do_download)


def find_free_host_port(start: int = 8081, end: int = 8089) -> int:
    used_ports = set()
    if docker_client:
        for c in docker_client.containers.list(all=True):
            ports = c.attrs.get("NetworkSettings", {}).get("Ports") or {}
            for _, mappings in ports.items():
                if mappings:
                    used_ports.add(int(mappings[0].get("HostPort", 0)))
    for port in range(start, end + 1):
        if port in used_ports:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise HTTPException(status_code=409, detail="No free ports in range 8081-8089")


def resolve_model_rel(rel: str) -> str:
    clean = rel.lstrip("/")
    if clean.startswith("models/"):
        clean = clean[len("models/"):]
    p = (MODELS_DIR / clean).resolve()
    if MODELS_DIR.resolve() not in p.parents:
        raise HTTPException(status_code=400, detail="Invalid model path")
    return clean


class SpawnRequest(BaseModel):
    model_file: Optional[str] = None
    filename: Optional[str] = None
    alias: Optional[str] = None
    engine: Optional[str] = None
    port: Optional[int] = None
    threads: Optional[int] = None
    ctx_size: Optional[int] = Field(
        default=32000,
        validation_alias=AliasChoices("ctx_size", "context_size", "n_ctx", "ctx"),
    )
    batch_size: int = 512
    vae_file: Optional[str] = None
    clip_l_file: Optional[str] = None
    t5xxl_file: Optional[str] = None
    llm_file: Optional[str] = None
    steps: Optional[int] = None
    strength: Optional[float] = 0.65
    cfg_scale: Optional[float] = None
    sampling_method: Optional[str] = None
    scheduler: Optional[str] = None
    seed: Optional[int] = None
    vae_tiling: bool = True
    offload_to_cpu: bool = False
    clip_on_cpu: bool = False
    vae_on_cpu: bool = False
    extra_flags: str = ""
    mmproj_file: Optional[str] = None


@app.post("/api/local/spawn")
async def api_local_spawn(req: SpawnRequest):
    if not docker_client:
        raise HTTPException(status_code=500, detail="Docker socket unavailable on node")

    target_file = req.model_file or req.filename
    if not target_file:
        raise HTTPException(status_code=422, detail="model_file or filename is required")

    clean_rel = resolve_model_rel(target_file)

    model_path = MODELS_DIR / clean_rel
    if not model_path.exists():
        raise HTTPException(status_code=404, detail=f"Model not found: {clean_rel}")

    hw = inspect_local_hardware()
    threads = req.threads or hw["recommended_threads"]
    port = req.port or find_free_host_port()

    engine = req.engine or ("sd" if is_diffusion_name(clean_rel) else "llama")

    safe_slug = re.sub(r"[^a-zA-Z0-9_.-]+", "-", Path(clean_rel).stem).strip("-")[:42]
    alias = req.alias or safe_slug
    prefix = "sd" if engine == "sd" else "llama"
    container_name = f"{prefix}-{safe_slug}-{port}"

    try:
        old = docker_client.containers.get(container_name)
        old.remove(force=True)
    except NotFound:
        pass

    host_models = resolve_host_models_path()
    labels = {
        "cpu_lab.managed": "true",
        "cpu_lab.engine": engine,
        "cpu_lab.alias": alias,
        "cpu_lab.model_file": clean_rel,
    }
    applied_config: Dict[str, Any] = {"threads": threads}

    if engine == "sd":
        family = detect_diffusion_family(clean_rel)
        companions = await asyncio.to_thread(ensure_diffusion_companions, family) if family else {}

        vae_path = f"/models/{resolve_model_rel(req.vae_file)}" if req.vae_file else companions.get("vae")
        clip_l_path = f"/models/{resolve_model_rel(req.clip_l_file)}" if req.clip_l_file else companions.get("clip_l")
        t5_path = f"/models/{resolve_model_rel(req.t5xxl_file)}" if req.t5xxl_file else companions.get("t5xxl")
        llm_path = f"/models/{resolve_model_rel(req.llm_file)}" if req.llm_file else companions.get("llm")

        defaults = COMPANION_RECIPES.get(family, {}).get("defaults", DEFAULT_SD_SETTINGS) if family else DEFAULT_SD_SETTINGS
        steps = req.steps if (req.steps is not None and req.steps > 0) else defaults.get("steps", 20)
        effective_cfg = req.cfg_scale if req.cfg_scale is not None else defaults.get("cfg_scale", 1.0)
        sampling_method = (req.sampling_method or "").strip() or defaults.get("sampling_method", "euler")
        scheduler = (req.scheduler or "").strip() or defaults.get("scheduler", "")
        raw_strength = req.strength if req.strength is not None else defaults.get("strength", 0.65)
        clamped_strength = max(0.05, min(1.0, float(raw_strength)))

        cmd = [
            "--listen-ip", "0.0.0.0",
            "--listen-port", "8080",
            "--threads", str(threads),
            "--attn-type", "off,diffusion=flash",
            "--sampling-method", sampling_method,
            "--cfg-scale", str(effective_cfg),
            "--strength", f"{clamped_strength:.2f}",
        ]
        if req.vae_tiling:
            cmd.append("--vae-tiling")
        if req.offload_to_cpu:
            cmd.append("--offload-to-cpu")
        if req.clip_on_cpu:
            cmd.append("--clip-on-cpu")
        if req.vae_on_cpu:
            cmd.append("--vae-on-cpu")
        if scheduler:
            cmd.extend(["--scheduler", scheduler])
        if req.seed is not None and req.seed != -1:
            cmd.extend(["--seed", str(req.seed)])
        if family:
            cmd.extend(["--diffusion-model", f"/models/{clean_rel}"])
        else:
            cmd.extend(["-m", f"/models/{clean_rel}"])
        if vae_path:
            cmd.extend(["--vae", vae_path])
        if clip_l_path:
            cmd.extend(["--clip_l", clip_l_path])
        if t5_path:
            cmd.extend(["--t5xxl", t5_path])
        if llm_path:
            cmd.extend(["--llm", llm_path])
        if steps:
            cmd.extend(["--steps", str(steps)])
        if req.extra_flags.strip():
            cmd.extend(shlex.split(req.extra_flags))

        applied_config.update({
            "family": family or "standard",
            "steps": steps,
            "strength": round(clamped_strength, 2),
            "cfg_scale": effective_cfg,
            "sampling_method": sampling_method,
            "scheduler": scheduler or "",
            "seed": req.seed if req.seed is not None else -1,
            "vae_tiling": req.vae_tiling,
        })
        labels["cpu_lab.sd_config"] = (
            f"steps={steps}, strength={clamped_strength:.2f}, cfg={effective_cfg}, sampler={sampling_method}"
            + (f", sched={scheduler}" if scheduler else "")
        )
        image = SD_IMAGE
    else:
        cmd = [
            "-m", f"/models/{clean_rel}",
            "--alias", alias,
            "--host", "0.0.0.0",
            "--port", "8080",
            "--ctx-size", str(req.ctx_size),
            "--threads", str(threads),
            "--batch-size", str(req.batch_size),
            "--metrics",
        ]
        if req.mmproj_file:
            mm_rel = resolve_model_rel(req.mmproj_file)
            if (MODELS_DIR / mm_rel).exists():
                cmd.extend(["--mmproj", f"/models/{mm_rel}"])
        if req.extra_flags.strip():
            cmd.extend(shlex.split(req.extra_flags))
        applied_config.update({"ctx_size": req.ctx_size, "batch_size": req.batch_size})
        image = LLAMA_IMAGE

    try:
        container = docker_client.containers.run(
            image=image,
            name=container_name,
            command=cmd,
            detach=True,
            restart_policy={"Name": "unless-stopped"},
            ports={"8080/tcp": port},
            volumes={host_models: {"bind": "/models", "mode": "rw"}},
            labels=labels,
        )
    except APIError as e:
        raise HTTPException(status_code=500, detail=f"Docker spawn failed: {e.explanation}")

    return {
        "status": "started",
        "node_name": NODE_NAME,
        "container_name": container.name,
        "engine": engine,
        "alias": alias,
        "port": port,
        "endpoint": f"http://{NODE_HOST_IP}:{port}",
        "config": applied_config,
        "command": cmd,
    }


@app.post("/api/local/containers/{container_name}/{action}")
async def api_local_container_action(container_name: str, action: str):
    if not docker_client:
        raise HTTPException(status_code=500, detail="Docker socket unavailable")
    try:
        c = docker_client.containers.get(container_name)
    except NotFound:
        raise HTTPException(status_code=404, detail="Container not found")

    if action == "stop":
        c.stop(timeout=10)
    elif action == "start":
        c.start()
    elif action == "restart":
        c.restart(timeout=10)
    elif action == "remove":
        c.remove(force=True)
    elif action == "logs":
        return {"logs": c.logs(tail=120).decode("utf-8", errors="replace")}
    else:
        raise HTTPException(status_code=400, detail="Unsupported action")
    return {"status": action, "container": container_name}


# =============================================================================
# CENTRAL CLUSTER CONTROL PLANE ENDPOINTS
# =============================================================================
class NodeRegisterRequest(BaseModel):
    name: str
    host_ip: str
    port: int = 8090
    role: str = "worker"


@app.get("/api/cluster/nodes")
async def api_cluster_nodes():
    conn = get_db()
    rows = [dict(r) for r in conn.execute("SELECT * FROM nodes ORDER BY role ASC, name ASC").fetchall()]
    conn.close()

    enriched = []
    async with httpx.AsyncClient(timeout=4.0) as client:
        for row in rows:
            if row["name"] == NODE_NAME:
                hw = inspect_local_hardware()
                containers = await api_local_containers()
                row["online"] = True
                row["status"] = "online"
                row["hardware"] = hw
                row["containers"] = containers
            else:
                try:
                    hw_r = await client.get(f"{row['agent_url']}/api/local/hardware")
                    ct_r = await client.get(f"{row['agent_url']}/api/local/containers")
                    is_ok = hw_r.status_code == 200
                    row["online"] = is_ok
                    row["status"] = "online" if is_ok else "degraded"
                    row["hardware"] = hw_r.json() if is_ok else None
                    row["containers"] = ct_r.json() if ct_r.status_code == 200 else []
                except Exception as e:
                    row["online"] = False
                    row["status"] = "offline"
                    row["error"] = str(e)
                    row["hardware"] = None
                    row["containers"] = []
            enriched.append(row)
    return enriched


@app.post("/api/cluster/nodes")
async def api_register_node(req: NodeRegisterRequest):
    agent_url = f"http://{req.host_ip}:{req.port}"
    conn = get_db()
    conn.execute(
        """
        INSERT INTO nodes (name, host_ip, agent_url, role, last_seen)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(name) DO UPDATE SET
            host_ip=excluded.host_ip,
            agent_url=excluded.agent_url,
            role=excluded.role,
            last_seen=excluded.last_seen
        """,
        (req.name, req.host_ip, agent_url, req.role, time.time()),
    )
    conn.commit()
    conn.close()
    return {"status": "registered", "name": req.name, "agent_url": agent_url}


async def get_node_agent_url(node_name: str) -> str:
    if node_name == NODE_NAME:
        return f"http://127.0.0.1:{PROFILER_PORT}"
    conn = get_db()
    row = conn.execute("SELECT agent_url FROM nodes WHERE name = ?", (node_name,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail=f"Unknown node: {node_name}")
    return row["agent_url"]


@app.post("/api/nodes/{node_name}/download")
async def api_node_download(node_name: str, req: DownloadRequest):
    if node_name == NODE_NAME:
        return await api_local_download(req)
    agent_url = await get_node_agent_url(node_name)
    async with httpx.AsyncClient(timeout=3600.0) as client:
        r = await client.post(f"{agent_url}/api/local/download", json=req.model_dump())
        if r.status_code >= 400:
            raise HTTPException(status_code=r.status_code, detail=r.text)
        return r.json()


@app.post("/api/nodes/{node_name}/spawn")
async def api_node_spawn(node_name: str, req: SpawnRequest):
    if node_name == NODE_NAME:
        res = await api_local_spawn(req)
    else:
        agent_url = await get_node_agent_url(node_name)
        try:
            async with httpx.AsyncClient(timeout=1800.0) as client:
                r = await client.post(f"{agent_url}/api/local/spawn", json=req.model_dump())
        except httpx.RequestError as e:
            raise HTTPException(
                status_code=502,
                detail=f"Agent on {node_name} ({agent_url}) failed: {type(e).__name__}: {e}",
            )
        if r.status_code >= 400:
            raise HTTPException(status_code=r.status_code, detail=r.text)
        res = r.json()

    target_file = req.model_file or req.filename or ""
    extra_args_json = json.dumps(res.get("config") or {})
    conn = get_db()
    conn.execute(
        """
        INSERT INTO model_registry (alias, node_name, container_name, port, engine, modality, model_file, extra_args, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(alias) DO UPDATE SET
            node_name=excluded.node_name,
            container_name=excluded.container_name,
            port=excluded.port,
            engine=excluded.engine,
            modality=excluded.modality,
            model_file=excluded.model_file,
            extra_args=excluded.extra_args,
            created_at=excluded.created_at
        """,
        (
            res["alias"],
            node_name,
            res["container_name"],
            res["port"],
            res["engine"],
            "image" if res["engine"] == "sd" else "chat",
            target_file,
            extra_args_json,
            time.time(),
        ),
    )
    conn.commit()
    conn.close()
    return res


@app.post("/api/nodes/{node_name}/containers/{container_name}/{action}")
async def api_node_container_action(node_name: str, container_name: str, action: str):
    if node_name == NODE_NAME:
        res = await api_local_container_action(container_name, action)
    else:
        agent_url = await get_node_agent_url(node_name)
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(f"{agent_url}/api/local/containers/{container_name}/{action}")
            if r.status_code >= 400:
                raise HTTPException(status_code=r.status_code, detail=r.text)
            res = r.json()

    if action in ("stop", "remove"):
        conn = get_db()
        conn.execute("DELETE FROM model_registry WHERE node_name = ? AND container_name = ?", (node_name, container_name))
        conn.commit()
        conn.close()
    return res


# =============================================================================
# HUGGING FACE GGUF SCANNER & HARDWARE COMPATIBILITY SCORER
# =============================================================================
SHARD_RE = re.compile(r"^(?P<base>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.I)


@app.get("/api/hf/inspect")
async def api_hf_inspect(repo_id: str):
    info = await asyncio.to_thread(
        lambda: HfApi(token=HF_TOKEN).model_info(repo_id, files_metadata=True)
    )
    nodes = await api_cluster_nodes()
    groups: Dict[str, Dict[str, Any]] = {}
    mmproj: List[str] = []
    for s in info.siblings or []:
        name = s.rfilename
        low = name.lower()
        if not low.endswith(".gguf"):
            continue
        if "mmproj" in low:
            mmproj.append(name)
            continue
        m = SHARD_RE.match(name)
        key = m.group("base") if m else name
        g = groups.setdefault(key, {"name": key, "files": [], "size_gb": 0.0})
        g["files"].append(name)
        g["size_gb"] += (s.size or 0) / (1024 ** 3)

    out = []
    for g in groups.values():
        g["files"].sort()
        size = round(g["size_gb"], 2)
        need = round(size + 1.5, 2)
        fit = {}
        for n in nodes:
            avail = (n.get("hardware") or {}).get("avail_ram_gb", 0)
            if not n.get("online"):
                fit[n["name"]] = "OFFLINE"
            elif avail >= need + 2.0:
                fit[n["name"]] = f"OPTIMAL ({avail}GB free)"
            elif avail >= need:
                fit[n["name"]] = f"TIGHT ({avail}GB free)"
            else:
                fit[n["name"]] = f"OOM RISK (needs {need}GB, has {avail}GB)"
        out.append({"name": g["name"], "files": g["files"], "size_gb": size,
                    "est_ram_gb": need, "node_fit": fit})
    out.sort(key=lambda x: x["size_gb"])
    return {"repo_id": repo_id, "mmproj": mmproj, "groups": out}


@app.get("/api/hf/search")
async def api_hf_search(q: str = "", modality: str = "chat", limit: int = 25):
    api = HfApi(token=HF_TOKEN)
    p_tags = MODALITY_PIPELINES.get(modality, ["text-generation"])
    results = []
    seen = set()
    for p_tag in p_tags:
        try:
            models = api.list_models(
                search=q or None,
                pipeline_tag=p_tag,
                library="gguf",
                sort="downloads",
                limit=limit,
            )
            for m in models:
                repo_pipeline = getattr(m, "pipeline_tag", None) or p_tag
                if modality == "image" and repo_pipeline in ("image-text-to-text", "image-to-text"):
                    continue
                if m.id in seen:
                    continue
                seen.add(m.id)
                results.append({
                    "repo_id": m.id,
                    "downloads": getattr(m, "downloads", 0) or 0,
                    "likes": getattr(m, "likes", 0) or 0,
                    "pipeline_tag": repo_pipeline,
                })
        except Exception:
            continue
    results.sort(key=lambda x: x["downloads"], reverse=True)
    return results[:limit]


@app.get("/api/nodes/{node_name}/recommendations")
async def api_node_recommendations(
    node_name: str,
    modality: str = Query("chat"),
    sort_by: str = Query("compat"),
):
    modality_key = modality.lower().strip()
    if modality_key not in MODALITY_PIPELINES:
        raise HTTPException(status_code=400, detail="Modality must be chat, image, or video")

    nodes = await api_cluster_nodes()
    node = next((n for n in nodes if n["name"] == node_name), None)
    if not node or not node.get("hardware"):
        raise HTTPException(status_code=404, detail=f"Node {node_name} offline or missing hardware profile")

    hw = node["hardware"]
    avail_ram = hw["avail_ram_gb"]
    simd = set(hw["simd_flags"])
    cores = hw["physical_cores"]

    api = HfApi(token=HF_TOKEN)
    seen_repos = set()
    candidate_repos = []

    for p_tag in MODALITY_PIPELINES[modality_key]:
        try:
            for m in api.list_models(pipeline_tag=p_tag, library="gguf", sort="downloads", limit=25):
                repo_pipeline = getattr(m, "pipeline_tag", None) or p_tag
                if modality_key == "image" and repo_pipeline in ("image-text-to-text", "image-to-text"):
                    continue
                if m.id not in seen_repos:
                    seen_repos.add(m.id)
                    candidate_repos.append((m.id, getattr(m, "downloads", 0) or 0, repo_pipeline))
        except Exception:
            continue

    recommendations = []
    for repo_id, downloads, repo_pipeline in candidate_repos[:18]:
        try:
            info = api.model_info(repo_id, files_metadata=True)
            ggufs = [
                s for s in (info.siblings or [])
                if s.rfilename.lower().endswith(".gguf") and "mmproj" not in s.rfilename.lower()
            ]
            if not ggufs:
                continue

            chosen = next((f for f in ggufs if "Q4_K_M" in f.rfilename), None) or ggufs[0]
            size_bytes = getattr(chosen, "size", None) or (4 * 1024 ** 3)
            size_gb = round(size_bytes / (1024 ** 3), 2)
            overhead_gb = 5.5 if modality_key == "image" else 1.5
            est_ram_gb = round(size_gb + overhead_gb, 2)

            if est_ram_gb > avail_ram * 0.92:
                continue

            ram_ratio = est_ram_gb / max(1.0, avail_ram)
            ram_score = max(5, int(45 * (1.0 - ram_ratio)))
            simd_score = 35 if ("AVX2" in simd or "AVX512F" in simd) else 20
            speed_score = min(20, max(4, int((cores / max(1.0, size_gb)) * 8)))
            compat_score = min(100, ram_score + simd_score + speed_score)

            if modality_key == "image":
                fam = detect_diffusion_family(f"{repo_id}/{chosen.rfilename}")
                steps = COMPANION_RECIPES.get(fam, {}).get("defaults", {}).get("steps", 8)
                est_speed = f"~{max(12, int((size_gb * steps * 2.2) / max(1, cores / 8)))}s / img"
            else:
                tok_s = round(max(1.5, (cores * 2.4) / max(1.5, size_gb)), 1)
                est_speed = f"~{tok_s} tok/s"

            recommendations.append({
                "repo_id": repo_id,
                "filename": chosen.rfilename,
                "pipeline_tag": repo_pipeline,
                "modality": modality_key,
                "engine": "sd" if modality_key == "image" else "llama",
                "size_gb": size_gb,
                "est_ram_gb": est_ram_gb,
                "compat_score": compat_score,
                "est_speed": est_speed,
                "downloads": downloads,
            })
        except Exception:
            continue

    if sort_by == "ram":
        recommendations.sort(key=lambda r: r["est_ram_gb"])
    elif sort_by == "speed":
        recommendations.sort(key=lambda r: r["size_gb"])
    else:
        recommendations.sort(key=lambda r: r["compat_score"], reverse=True)

    return recommendations


# =============================================================================
# ZERO-TIMEOUT OPENAI COMPATIBLE ROUTER (/v1/models, /v1/chat/completions, /v1/images/*)
# =============================================================================
async def discover_active_backends() -> List[Dict[str, Any]]:
    nodes = await api_cluster_nodes()
    backends = []
    for n in nodes:
        if not n.get("online"):
            continue
        for c in n.get("containers", []):
            if c.get("status") == "running" and c.get("host_port"):
                backends.append({
                    "node_name": n["name"],
                    "host_ip": n["host_ip"],
                    "port": c["host_port"],
                    "base_url": f"http://{n['host_ip']}:{c['host_port']}",
                    "engine": c.get("engine", "llama"),
                    "alias": c.get("alias") or c["name"],
                    "container_name": c["name"],
                })
    return backends


@app.get("/v1/models")
async def openai_list_models():
    backends = await discover_active_backends()
    data = []
    for b in backends:
        data.append({
            "id": b["alias"],
            "object": "model",
            "created": int(time.time()),
            "owned_by": f"{b['node_name']}:{b['engine']}",
        })
    return {"object": "list", "data": data}


@app.post("/v1/chat/completions")
async def openai_chat_completions(request: Request):
    body = await request.json()
    requested_model = body.get("model", "")
    stream = bool(body.get("stream", False))

    backends = [b for b in await discover_active_backends() if b["engine"] == "llama"]
    if not backends:
        raise HTTPException(status_code=503, detail="No running llama-server containers found on cluster")

    target = next((b for b in backends if b["alias"] == requested_model), backends[0])

    # Strip inline image_url blocks when forwarding to text-only llama-server containers
    # so Open-WebUI attachments don't trigger mmproj errors during tool/chat calls.
    for msg in body.get("messages", []):
        if isinstance(msg.get("content"), list):
            text_parts = [p.get("text", "") for p in msg["content"] if p.get("type") == "text"]
            msg["content"] = "\n".join(text_parts)

    upstream_url = f"{target['base_url']}/v1/chat/completions"

    run_id = str(uuid.uuid4())
    t0 = time.perf_counter()

    if stream:
        async def event_stream():
            ttft_ms = 0.0
            first_chunk = True
            completion_tokens = 0
            status = "ok"
            err_msg = None
            try:
                async with httpx.AsyncClient(timeout=None) as client:
                    async with client.stream("POST", upstream_url, json=body) as resp:
                        async for chunk in resp.aiter_bytes():
                            if first_chunk:
                                ttft_ms = (time.perf_counter() - t0) * 1000.0
                                first_chunk = False
                            completion_tokens += chunk.count(b"\"content\":")
                            yield chunk
            except Exception as e:
                status = "error"
                err_msg = str(e)
                yield f"data: {json.dumps({'error': err_msg})}\n\n".encode("utf-8")
            finally:
                total_ms = (time.perf_counter() - t0) * 1000.0
                gen_sec = max(0.001, (total_ms - ttft_ms) / 1000.0)
                tps = round(completion_tokens / gen_sec, 2)
                conn = get_db()
                conn.execute(
                    """
                    INSERT INTO telemetry_runs (id, timestamp, node_name, model_alias, modality, completion_tokens, ttft_ms, total_ms, tokens_per_sec, status, error_detail)
                    VALUES (?, ?, ?, ?, 'chat', ?, ?, ?, ?, ?, ?)
                    """,
                    (run_id, time.time(), target["node_name"], target["alias"], completion_tokens, round(ttft_ms, 1), round(total_ms, 1), tps, status, err_msg),
                )
                conn.commit()
                conn.close()

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    async with httpx.AsyncClient(timeout=None) as client:
        r = await client.post(upstream_url, json=body)
        total_ms = (time.perf_counter() - t0) * 1000.0
        payload = r.json()
        usage = payload.get("usage", {})
        comp_toks = usage.get("completion_tokens", 0)
        tps = round(comp_toks / max(0.001, total_ms / 1000.0), 2)
        conn = get_db()
        conn.execute(
            """
            INSERT INTO telemetry_runs (id, timestamp, node_name, model_alias, modality, prompt_tokens, completion_tokens, ttft_ms, total_ms, tokens_per_sec, status)
            VALUES (?, ?, ?, ?, 'chat', ?, ?, ?, ?, ?, 'ok')
            """,
            (run_id, time.time(), target["node_name"], target["alias"], usage.get("prompt_tokens", 0), comp_toks, round(total_ms, 1), round(total_ms, 1), tps),
        )
        conn.commit()
        conn.close()
        return JSONResponse(status_code=r.status_code, content=payload)


@app.post("/v1/images/generations")
async def openai_images_generations(request: Request):
    body = await request.json()
    requested_model = body.get("model", "")

    sd_backends = [b for b in await discover_active_backends() if b["engine"] == "sd"]
    if not sd_backends:
        raise HTTPException(
            status_code=503,
            detail="No running sd-server container found. Spawn an image model on ai-bob or ai-phill first.",
        )

    target = next((b for b in sd_backends if b["alias"] == requested_model), sd_backends[0])
    upstream_url = f"{target['base_url']}/v1/images/generations"

    saved_cfg = get_registered_extra_args(target["alias"])
    body.setdefault("size", "512x512")
    body.setdefault("response_format", "b64_json")
    for k in ("steps", "cfg_scale", "sampling_method", "scheduler", "seed"):
        if k not in body and saved_cfg.get(k) not in (None, "", -1):
            body[k] = saved_cfg[k]

    run_id = str(uuid.uuid4())
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=None) as client:
            r = await client.post(upstream_url, json=body)
            total_ms = (time.perf_counter() - t0) * 1000.0
            conn = get_db()
            conn.execute(
                """
                INSERT INTO telemetry_runs (id, timestamp, node_name, model_alias, modality, ttft_ms, total_ms, status, error_detail)
                VALUES (?, ?, ?, ?, 'image', ?, ?, ?, ?)
                """,
                (
                    run_id,
                    time.time(),
                    target["node_name"],
                    target["alias"],
                    round(total_ms, 1),
                    round(total_ms, 1),
                    "ok" if r.status_code < 400 else "error",
                    None if r.status_code < 400 else r.text[:400],
                ),
            )
            conn.commit()
            conn.close()
            return JSONResponse(status_code=r.status_code, content=r.json())
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"sd-server upstream error: {e}")


@app.post("/v1/images/edits")
async def proxy_image_edits(request: Request):
    sd_backends = [b for b in await discover_active_backends() if b["engine"] == "sd"]
    if not sd_backends:
        raise HTTPException(
            status_code=503,
            detail="No running sd-server container found. Spawn an image model on ai-bob or ai-phill first.",
        )

    content_type_hdr = request.headers.get("content-type", "")
    files = []
    data = {}

    if "application/json" in content_type_hdr:
        payload = await request.json()
        requested_model = str(payload.get("model") or "")
        for k in ("prompt", "size", "response_format", "steps", "strength", "cfg_scale", "sampling_method", "scheduler", "seed", "n"):
            if payload.get(k) is not None:
                data[k] = str(payload[k])

        raw_urls = payload.get("image_urls") or ([payload["image"]] if payload.get("image") else [])
        if isinstance(raw_urls, str):
            raw_urls = [raw_urls]

        async with httpx.AsyncClient(timeout=60.0) as fetch_client:
            for idx, raw_url in enumerate(raw_urls):
                clean_ref = re.sub(r"^https?://example\.com/", "", str(raw_url).strip())
                if not clean_ref:
                    continue
                if clean_ref.startswith("data:image/"):
                    header, b64_data = clean_ref.split(",", 1)
                    mime = header.split(";")[0].replace("data:", "") or "image/png"
                    files.append(("image", (f"input_{idx}.png", base64.b64decode(b64_data), mime)))
                elif clean_ref.startswith(("http://", "https://")):
                    r = await fetch_client.get(clean_ref)
                    if r.status_code >= 400:
                        raise HTTPException(status_code=400, detail=f"Failed to fetch image URL: {clean_ref}")
                    files.append(("image", (f"input_{idx}.png", r.content, r.headers.get("content-type", "image/png"))))
                else:
                    # Bare Open-WebUI file UUID: match local upload on disk if mounted, or fetch via Open-WebUI API
                    upload_matches = list(Path("/data/open-webui/uploads").glob(f"{clean_ref}*")) if Path("/data/open-webui/uploads").exists() else []
                    if upload_matches:
                        files.append(("image", (upload_matches[0].name, upload_matches[0].read_bytes(), "image/png")))
                    else:
                        owui_url = f"http://{NODE_HOST_IP}:3000/api/v1/files/{clean_ref}/content"
                        r = await fetch_client.get(owui_url)
                        if r.status_code >= 400:
                            raise HTTPException(status_code=400, detail=f"Error loading image ID '{clean_ref}' (HTTP {r.status_code})")
                        files.append(("image", (f"{clean_ref}.png", r.content, r.headers.get("content-type", "image/png"))))
    else:
        form = await request.form()
        requested_model = str(form.get("model") or "")
        for key, value in form.multi_items():
            if hasattr(value, "filename") and value.filename:
                file_bytes = await value.read()
                content_type = value.content_type or "image/png"
                files.append((key, (value.filename, file_bytes, content_type)))
            else:
                data[key] = str(value)

    if not files:
        raise HTTPException(status_code=400, detail="Missing 'image' file or valid 'image_urls'.")

    target = next((b for b in sd_backends if b["alias"] == requested_model), sd_backends[0])
    upstream_url = f"{target['base_url']}/v1/images/edits"

    saved_cfg = get_registered_extra_args(target["alias"])
    data.setdefault("size", "512x512")
    data.setdefault("response_format", "b64_json")
    for k in ("steps", "strength", "cfg_scale", "sampling_method", "scheduler", "seed"):
        if k not in data and saved_cfg.get(k) not in (None, "", -1):
            data[k] = str(saved_cfg[k])

    run_id = str(uuid.uuid4())
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=None) as client:
            upstream = await client.post(upstream_url, data=data, files=files)
            total_ms = (time.perf_counter() - t0) * 1000.0
            conn = get_db()
            conn.execute(
                """
                INSERT INTO telemetry_runs (id, timestamp, node_name, model_alias, modality, ttft_ms, total_ms, status, error_detail)
                VALUES (?, ?, ?, ?, 'image', ?, ?, ?, ?)
                """,
                (
                    run_id,
                    time.time(),
                    target["node_name"],
                    target["alias"],
                    round(total_ms, 1),
                    round(total_ms, 1),
                    "ok" if upstream.status_code < 400 else "error",
                    None if upstream.status_code < 400 else upstream.text[:400],
                ),
            )
            conn.commit()
            conn.close()
            return Response(
                content=upstream.content,
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type", "application/json"),
            )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"sd-server edit upstream error: {e}")

@app.get("/api/telemetry")
async def api_telemetry(limit: int = 50):
    conn = get_db()
    rows = [dict(r) for r in conn.execute("SELECT * FROM telemetry_runs ORDER BY timestamp DESC LIMIT ?", (limit,)).fetchall()]
    conn.close()
    return rows


@app.get("/", response_class=HTMLResponse)
async def root_dashboard():
    index_file = Path("static/index.html")
    if index_file.exists():
        return index_file.read_text(encoding="utf-8")
    return "<h1>CPU LLM & Diffusion Cluster Lab</h1><p>API online at /docs</p>"