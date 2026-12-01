import os
import re
import time
import json
import sqlite3
import asyncio
from pathlib import Path
from typing import Optional, List, Dict, Any

import docker
import httpx
from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from huggingface_hub import HfApi, hf_hub_download

ROLE = os.getenv("ROLE", "central")
NODE_NAME = os.getenv("NODE_NAME", "ai-bob")
NODE_HOST_IP = os.getenv("NODE_HOST_IP", "10.132.4.161")
HOST_MODELS_PATH = os.getenv("HOST_MODELS_PATH", "/models")
HF_TOKEN = os.getenv("HF_TOKEN", "")
MODELS_DIR = Path(os.getenv("MODELS_DIR", "/models"))
DATA_DIR = Path(os.getenv("DATA_DIR", "/data"))
DB_PATH = DATA_DIR / "cluster_lab.db"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="CPU LLM Cluster Lab")

MODALITY_PIPELINES = {
    "chat": ["text-generation"],
    "image": ["text-to-image", "image-to-image", "image-text-to-image"],
    "video": ["video-text-to-text", "text-to-video", "image-to-video"],
}

MODALITY_FALLBACK_QUERIES = {
    "chat": ["instruct gguf", "chat gguf"],
    "image": ["flux gguf", "sdxl gguf", "qwen image gguf"],
    "video": ["video gguf", "vl gguf", "wan gguf"],
}


@app.get("/api/nodes/{node_name}/recommendations")
async def get_node_recommendations(
    node_name: str,
    modality: str = "chat",
    ctx_size: int = 4096,
    sort_by: str = "compat",
):
    modality_key = modality.lower().strip()
    if modality_key not in MODALITY_PIPELINES:
        raise HTTPException(status_code=400, detail="Modality must be chat, image, or video")

    nodes = await api_cluster_nodes()
    node = next((n for n in nodes if n["name"] == node_name), None)
    if not node:
        raise HTTPException(status_code=404, detail=f"Node '{node_name}' not found")

    hw = node.get("hardware", {})
    free_ram = float(hw.get("avail_ram_gb", 0))
    cores = int(hw.get("physical_cores", 8))
    simd_flags = [f.upper() for f in hw.get("simd_flags", [])]
    has_avx2 = "AVX2" in simd_flags
    has_avx512 = any("AVX512" in f for f in simd_flags)

    # Reserve ~15% (min 2.5 GB) for OS + KV cache overhead so node never OOMs
    max_usable_ram = max(0.5, min(free_ram - 2.5, free_ram * 0.85))
    speed_mult = 1.35 if has_avx512 else (1.0 if has_avx2 else 0.65)

    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    candidate_repos = []
    seen_repos = set()

    # 1. Query Hugging Face live by modality pipeline tags + GGUF filter
    for p_tag in MODALITY_PIPELINES[modality_key]:
        try:
            for m in api.list_models(filter=["gguf", p_tag], sort="downloads", limit=30):
                if m.id not in seen_repos:
                    seen_repos.add(m.id)
                    candidate_repos.append((m.id, getattr(m, "downloads", 0) or 0, p_tag))
        except Exception:
            continue

    # 2. Supplement with keyword + GGUF searches if fewer than 25 candidate repos found
    if len(candidate_repos) < 25:
        for q in MODALITY_FALLBACK_QUERIES[modality_key]:
            try:
                for m in api.list_models(search=q, filter="gguf", sort="downloads", limit=25):
                    if m.id not in seen_repos:
                        seen_repos.add(m.id)
                        candidate_repos.append((m.id, getattr(m, "downloads", 0) or 0, modality_key))
            except Exception:
                continue

    candidate_repos.sort(key=lambda x: x[1], reverse=True)

    recommendations = []
    preferred_quants = ("Q4_K_M", "Q4_K_S", "Q5_K_M", "Q8_0") if has_avx2 else ("Q4_0", "Q4_1", "Q8_0", "Q4_K_M")

    # 3. Inspect real GGUF file sizes & quantization metadata against this node's RAM & SIMD
    for repo_id, downloads, p_tag in candidate_repos:
        if len(recommendations) >= 12:
            break
        try:
            info = api.model_info(repo_id=repo_id, files_metadata=True)
        except Exception:
            continue

        gguf_files = []
        mmproj_files = []

        for s in (info.siblings or []):
            fname = s.rfilename
            if not fname.lower().endswith(".gguf"):
                continue
            if "mmproj" in fname.lower():
                mmproj_files.append((fname, round((s.size or 0) / (1024 ** 3), 2)))
                continue
            size_gb = round((s.size or 0) / (1024 ** 3), 2)
            if size_gb > 0.15:
                gguf_files.append((fname, size_gb))

        if not gguf_files:
            continue

        # Prefer F16 or Q8_0 mmproj if multiple projector files exist
        mmproj_files.sort(key=lambda x: ("f16" in x[0].lower() or "q8_0" in x[0].lower()), reverse=True)
        chosen_mmproj = mmproj_files[0][0] if mmproj_files else None
        mmproj_gb = mmproj_files[0][1] if mmproj_files else 0.0

        best_choice = None
        for fname, size_gb in gguf_files:
            kv_overhead_gb = round(0.6 + (ctx_size / 4096.0) * (0.35 + size_gb * 0.05) + mmproj_gb, 2)
            total_req_ram = round(size_gb + kv_overhead_gb, 2)

            if total_req_ram > max_usable_ram:
                continue

            q_match = re.search(r"(Q\d_[A-Z0-9_]+|IQ\d_[A-Z0-9_]+|F16|BF16)", fname, re.IGNORECASE)
            quant = q_match.group(1).upper() if q_match else "GGUF"

            quant_rank = 0
            for idx, pq in enumerate(preferred_quants):
                if pq in quant:
                    quant_rank = len(preferred_quants) - idx
                    break

            # --- Hardware Compatibility Score (0–100) ---
            # 1. RAM Headroom (up to 45 pts)
            ram_ratio = total_req_ram / max(1.0, free_ram)
            if ram_ratio <= 0.50:
                ram_pts = 45
            elif ram_ratio <= 0.70:
                ram_pts = 38
            elif ram_ratio <= 0.85:
                ram_pts = 25
            else:
                ram_pts = 10

            # 2. SIMD & Quantization Kernel Match (up to 35 pts)
            if has_avx512 and any(q in quant for q in ("Q4_K_M", "Q5_K_M", "Q8_0")):
                simd_pts = 35
            elif has_avx2 and any(q in quant for q in ("Q4_K_M", "Q4_K_S", "Q5_K_M", "Q8_0")):
                simd_pts = 35
            elif not has_avx2 and any(q in quant for q in ("Q4_0", "Q4_1", "Q8_0")):
                simd_pts = 35
            elif "IQ" in quant and not has_avx2:
                simd_pts = 12
            else:
                simd_pts = 22

            # 3. CPU Throughput Score (up to 20 pts)
            est_tps = round(max(0.2, (28.0 / max(1.0, size_gb)) * (cores / 8.0) * speed_mult), 1)
            speed_pts = min(20, int(round((est_tps / 15.0) * 20)))

            compat_score = min(100, ram_pts + simd_pts + speed_pts)
            compat_tier = (
                "Excellent" if compat_score >= 85
                else "Good" if compat_score >= 70
                else "Fair" if compat_score >= 50
                else "Heavy"
            )
            compat_reason = f"RAM {ram_pts}/45 • SIMD {simd_pts}/35 • Speed {speed_pts}/20"

            selection_score = (quant_rank * 100) + total_req_ram
            if best_choice is None or selection_score > best_choice["_score"]:
                fit_label = "OPTIMAL" if total_req_ram <= free_ram * 0.70 else "TIGHT"
                if chosen_mmproj:
                    fit_label += " + MMPROJ"

                best_choice = {
                    "_score": selection_score,
                    "repo": repo_id,
                    "file": fname,
                    "params": f"{quant} • ↓{downloads:,}",
                    "tier": f"{fit_label} ({p_tag})",
                    "ram_gb": total_req_ram,
                    "ram_utilization_pct": round((total_req_ram / max(1.0, free_ram)) * 100, 1),
                    "est_tok_per_sec": est_tps,
                    "compat_score": compat_score,
                    "compat_tier": compat_tier,
                    "compat_reason": compat_reason,
                    "recommended_threads": cores,
                    "mmproj_file": chosen_mmproj,
                }

        if best_choice:
            best_choice.pop("_score", None)
            recommendations.append(best_choice)

    if sort_by == "ram":
        recommendations.sort(key=lambda x: x["ram_gb"], reverse=True)
    elif sort_by == "speed":
        recommendations.sort(key=lambda x: x["est_tok_per_sec"], reverse=True)
    else:
        recommendations.sort(key=lambda x: (x["compat_score"], x["ram_gb"]), reverse=True)

    return {
        "node": node_name,
        "modality": modality_key,
        "free_ram_gb": free_ram,
        "avx2": has_avx2,
        "recommendations": recommendations[:10],
    }


app.mount("/static", StaticFiles(directory="static"), name="static")

try:
    docker_client = docker.from_env()
except Exception as e:
    docker_client = None
    print(f"Warning: Docker socket unavailable: {e}")


# =====================================================================
# DATABASE & INITIAL SEEDING (ai-bob & ai-phill)
# =====================================================================
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cur = conn.cursor()
    cur.executescript("""
    CREATE TABLE IF NOT EXISTS nodes (
        name TEXT PRIMARY KEY,
        host_ip TEXT NOT NULL,
        agent_url TEXT NOT NULL,
        role TEXT DEFAULT 'worker'
    );
    CREATE TABLE IF NOT EXISTS endpoints (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        node_name TEXT NOT NULL,
        alias TEXT UNIQUE NOT NULL,
        model_file TEXT NOT NULL,
        url TEXT NOT NULL,
        port INTEGER NOT NULL,
        container_name TEXT,
        flags TEXT,
        status TEXT DEFAULT 'running'
    );
    CREATE TABLE IF NOT EXISTS experiments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
        node_name TEXT,
        model_alias TEXT,
        flags TEXT,
        prompt_tokens INTEGER,
        completion_tokens INTEGER,
        ttft_sec REAL,
        total_sec REAL,
        tokens_per_sec REAL,
        status TEXT,
        error_detail TEXT
    );
    """)
    cur.execute("SELECT COUNT(*) as c FROM nodes")
    if cur.fetchone()["c"] == 0 and ROLE == "central":
        cur.execute(
            "INSERT INTO nodes (name, host_ip, agent_url, role) VALUES (?, ?, ?, ?)",
            ("ai-bob", "10.132.4.161", "http://10.132.4.161:8090", "central"),
        )
        cur.execute(
            "INSERT INTO nodes (name, host_ip, agent_url, role) VALUES (?, ?, ?, ?)",
            ("ai-phill", "10.132.1.171", "http://10.132.1.171:8090", "worker"),
        )
    conn.commit()
    conn.close()


init_db()


# =====================================================================
# LINUX HARDWARE INSPECTOR
# =====================================================================
def inspect_local_hardware() -> Dict[str, Any]:
    cpu_path = Path("/host/proc/cpuinfo") if Path("/host/proc/cpuinfo").exists() else Path("/proc/cpuinfo")
    mem_path = Path("/host/proc/meminfo") if Path("/host/proc/meminfo").exists() else Path("/proc/meminfo")

    cpu_model = "Unknown CPU"
    flags = set()
    physical_ids = set()
    core_ids = set()
    logical_cores = 0

    if cpu_path.exists():
        text = cpu_path.read_text(errors="ignore")
        phys_id = "0"
        for line in text.splitlines():
            if line.startswith("processor"):
                logical_cores += 1
            elif line.startswith("model name") and cpu_model == "Unknown CPU":
                cpu_model = line.split(":", 1)[1].strip()
            elif line.startswith("physical id"):
                phys_id = line.split(":", 1)[1].strip()
                physical_ids.add(phys_id)
            elif line.startswith("core id"):
                core_ids.add((phys_id, line.split(":", 1)[1].strip()))
            elif line.startswith("flags") and not flags:
                flags = set(line.split(":", 1)[1].strip().split())

    physical_cores = len(core_ids) if core_ids else max(1, logical_cores // 2)
    numa_nodes = max(1, len(physical_ids))

    total_ram_gb = 0.0
    avail_ram_gb = 0.0
    if mem_path.exists():
        for line in mem_path.read_text(errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                total_ram_gb = round(int(line.split()[1]) / (1024 * 1024), 2)
            elif line.startswith("MemAvailable:"):
                avail_ram_gb = round(int(line.split()[1]) / (1024 * 1024), 2)

    simd = []
    for f in ["avx", "avx2", "avx512f", "avx512_vnni", "amx_tile"]:
        if f in flags:
            simd.append(f.upper())

    if "AVX512F" in simd:
        rec_quant = "Q4_K_M or Q5_K_M (AVX-512 accelerated)"
    elif "AVX2" in simd:
        rec_quant = "Q4_K_M (AVX2 optimal)"
    else:
        rec_quant = "Q4_0 or Q8_0 (Legacy non-AVX2 CPU optimization)"

    local_models = []
    for f in sorted(MODELS_DIR.glob("*.gguf")):
        local_models.append({
            "filename": f.name,
            "size_gb": round(f.stat().st_size / (1024**3), 2),
        })

    return {
        "node_name": NODE_NAME,
        "host_ip": NODE_HOST_IP,
        "role": ROLE,
        "cpu_model": cpu_model,
        "physical_cores": physical_cores,
        "logical_cores": logical_cores,
        "numa_nodes": numa_nodes,
        "simd_flags": simd,
        "total_ram_gb": total_ram_gb,
        "avail_ram_gb": avail_ram_gb,
        "recommended_threads": physical_cores,
        "recommended_quant": rec_quant,
        "suggested_flags": f"--threads {physical_cores} --ctx-size 4096 --batch-size 512",
        "local_models": local_models,
    }


@app.get("/api/local/hardware")
def api_local_hardware():
    return inspect_local_hardware()


# =====================================================================
# LOCAL DOCKER CONTAINER CONTROL (SPAWN / STOP / LIST)
# =====================================================================
class SpawnRequest(BaseModel):
    model_file: str
    alias: str
    port: int
    threads: int = 8
    ctx_size: int = 4096
    batch_size: int = 512
    extra_flags: str = ""
    mmproj_file: Optional[str] = None


@app.get("/api/local/containers")
def api_local_containers():
    if not docker_client:
        return []
    containers = docker_client.containers.list(all=True)
    result = []
    for c in containers:
        try:
            image_tags = str(c.image.tags)
        except Exception:
            image_tags = ""
        if "llama" in c.name or "ggml-org/llama.cpp" in image_tags:
            ports = c.attrs.get("NetworkSettings", {}).get("Ports", {})
            host_port = None
            for _, mappings in (ports or {}).items():
                if mappings:
                    host_port = mappings[0].get("HostPort")
            result.append({
                "id": c.short_id,
                "name": c.name,
                "status": c.status,
                "exit_code": c.attrs.get("State", {}).get("ExitCode"),
                "oom_killed": c.attrs.get("State", {}).get("OOMKilled", False),
                "host_port": host_port,
                "command": " ".join(c.attrs.get("Config", {}).get("Cmd") or []),
            })
    return result


@app.post("/api/local/spawn")
def api_local_spawn(req: SpawnRequest):
    if not docker_client:
        raise HTTPException(500, "Docker socket not mounted on this node")

    model_path = MODELS_DIR / req.model_file
    if not model_path.exists():
        raise HTTPException(404, f"Model file {req.model_file} not found in {MODELS_DIR} on {NODE_NAME}")

    cname = f"llama-{req.port}"
    try:
        old = docker_client.containers.get(cname)
        old.remove(force=True)
    except Exception:
        pass

    cmd = [
        "-m", f"/models/{req.model_file}",
        "--alias", req.alias,
        "--host", "0.0.0.0",
        "--port", "8080",
        "--ctx-size", str(req.ctx_size),
        "--threads", str(req.threads),
        "--batch-size", str(req.batch_size),
        "--metrics",
    ]
    if req.mmproj_file and (MODELS_DIR / req.mmproj_file).exists():
        cmd.extend(["--mmproj", f"/models/{req.mmproj_file}"])
    if req.extra_flags.strip():
        cmd.extend(req.extra_flags.strip().split())

    expanded_host_path = os.path.abspath(os.path.expanduser(HOST_MODELS_PATH))
    host_mount = expanded_host_path if HOST_MODELS_PATH != "/models" else str(MODELS_DIR.resolve())

    container = docker_client.containers.run(
        image="ghcr.io/ggml-org/llama.cpp:server",
        name=cname,
        detach=True,
        restart_policy={"Name": "unless-stopped"},
        ports={"8080/tcp": req.port},
        volumes={host_mount: {"bind": "/models", "mode": "ro"}},
        command=cmd,
    )
    return {
        "status": "started",
        "container_name": cname,
        "container_id": container.short_id,
        "url": f"http://{NODE_HOST_IP}:{req.port}",
        "flags": " ".join(cmd),
    }


@app.post("/api/local/stop/{container_name}")
def api_local_stop(container_name: str):
    if not docker_client:
        raise HTTPException(500, "Docker socket not mounted")
    try:
        c = docker_client.containers.get(container_name)
        c.remove(force=True)
        return {"status": "stopped", "container_name": container_name}
    except docker.errors.NotFound:
        return {"status": "not_found", "container_name": container_name}


class DownloadRequest(BaseModel):
    repo_id: str
    filename: str
    mmproj_file: Optional[str] = None


download_status: Dict[str, Any] = {}


def _bg_download(repo_id: str, filename: str, mmproj_file: Optional[str] = None):
    key = f"{NODE_NAME}:{filename}"
    download_status[key] = {"state": "downloading", "repo_id": repo_id, "filename": filename}
    try:
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(MODELS_DIR),
            token=HF_TOKEN or None,
        )
        if mmproj_file:
            download_status[key]["state"] = "downloading_mmproj"
            hf_hub_download(
                repo_id=repo_id,
                filename=mmproj_file,
                local_dir=str(MODELS_DIR),
                token=HF_TOKEN or None,
            )
        download_status[key] = {
            "state": "completed",
            "repo_id": repo_id,
            "filename": filename,
            "mmproj_file": mmproj_file,
        }
    except Exception as e:
        download_status[key] = {"state": "error", "error": str(e), "filename": filename}


@app.post("/api/local/download")
def api_local_download(req: DownloadRequest, bg: BackgroundTasks):
    bg.add_task(_bg_download, req.repo_id, req.filename, req.mmproj_file)
    return {
        "status": "queued",
        "node": NODE_NAME,
        "filename": req.filename,
        "mmproj_file": req.mmproj_file,
    }


@app.get("/api/local/downloads")
def api_local_downloads():
    return download_status


# =====================================================================
# CENTRAL CLUSTER ORCHESTRATION ENDPOINTS
# =====================================================================
class NodeRegister(BaseModel):
    name: str
    host_ip: str
    agent_url: str
    role: str = "worker"


@app.get("/api/cluster/nodes")
async def api_cluster_nodes():
    conn = get_db()
    nodes = [dict(r) for r in conn.execute("SELECT * FROM nodes").fetchall()]
    conn.close()

    enriched = []
    async with httpx.AsyncClient(timeout=5.0) as client:
        for n in nodes:
            if n["name"] == NODE_NAME:
                n["online"] = True
                n["hardware"] = inspect_local_hardware()
                n["containers"] = api_local_containers()
                enriched.append(n)
                continue
            try:
                hw_resp = await client.get(f"{n['agent_url']}/api/local/hardware")
                ct_resp = await client.get(f"{n['agent_url']}/api/local/containers")
                n["online"] = True
                n["hardware"] = hw_resp.json()
                n["containers"] = ct_resp.json()
            except Exception as e:
                n["online"] = False
                n["error"] = str(e)
                n["hardware"] = {}
                n["containers"] = []
            enriched.append(n)
    return enriched


@app.post("/api/cluster/nodes")
def api_add_node(node: NodeRegister):
    conn = get_db()
    conn.execute(
        "INSERT OR REPLACE INTO nodes (name, host_ip, agent_url, role) VALUES (?, ?, ?, ?)",
        (node.name, node.host_ip, node.agent_url.rstrip("/"), node.role),
    )
    conn.commit()
    conn.close()
    return {"status": "ok"}


class ClusterLaunchRequest(BaseModel):
    node_name: str
    model_file: str
    alias: str
    port: Optional[int] = None
    threads: Optional[int] = None
    ctx_size: int = 4096
    batch_size: int = 512
    extra_flags: str = ""
    mmproj_file: Optional[str] = None


@app.post("/api/cluster/launch")
async def api_cluster_launch(req: ClusterLaunchRequest):
    conn = get_db()
    node = conn.execute("SELECT * FROM nodes WHERE name = ?", (req.node_name,)).fetchone()
    if not node:
        conn.close()
        raise HTTPException(404, f"Node '{req.node_name}' not found")

    port = req.port
    if not port:
        used = {
            r["port"]
            for r in conn.execute("SELECT port FROM endpoints WHERE node_name = ?", (req.node_name,)).fetchall()
        }
        port = 8081
        while port in used:
            port += 1

    async with httpx.AsyncClient(timeout=30.0) as client:
        threads = req.threads
        if not threads:
            hw = (await client.get(f"{node['agent_url']}/api/local/hardware")).json()
            threads = hw.get("recommended_threads", 8)

        payload = {
            "model_file": req.model_file,
            "alias": req.alias,
            "port": port,
            "threads": threads,
            "ctx_size": req.ctx_size,
            "batch_size": req.batch_size,
            "extra_flags": req.extra_flags,
            "mmproj_file": req.mmproj_file,
        }
        resp = await client.post(f"{node['agent_url']}/api/local/spawn", json=payload)
        if resp.status_code != 200:
            conn.close()
            raise HTTPException(resp.status_code, resp.text)
        data = resp.json()

    conn.execute(
        """INSERT OR REPLACE INTO endpoints
           (node_name, alias, model_file, url, port, container_name, flags, status)
           VALUES (?, ?, ?, ?, ?, ?, ?, 'running')""",
        (
            req.node_name,
            req.alias,
            req.model_file,
            data["url"],
            port,
            data["container_name"],
            data["flags"],
        ),
    )
    conn.commit()
    conn.close()
    return {"status": "launched", "alias": req.alias, "node": req.node_name, "url": data["url"], "port": port}


@app.post("/api/cluster/stop/{endpoint_id}")
async def api_cluster_stop(endpoint_id: int):
    conn = get_db()
    ep = conn.execute("SELECT * FROM endpoints WHERE id = ?", (endpoint_id,)).fetchone()
    if not ep:
        conn.close()
        raise HTTPException(404, "Endpoint not found")
    node = conn.execute("SELECT * FROM nodes WHERE name = ?", (ep["node_name"],)).fetchone()
    if node and ep["container_name"]:
        async with httpx.AsyncClient(timeout=15.0) as client:
            try:
                await client.post(f"{node['agent_url']}/api/local/stop/{ep['container_name']}")
            except Exception:
                pass
    conn.execute("DELETE FROM endpoints WHERE id = ?", (endpoint_id,))
    conn.commit()
    conn.close()
    return {"status": "stopped_and_removed"}


@app.get("/api/cluster/endpoints")
async def api_cluster_endpoints():
    conn = get_db()
    rows = [dict(r) for r in conn.execute("SELECT * FROM endpoints").fetchall()]
    conn.close()
    async with httpx.AsyncClient(timeout=2.5) as client:
        for r in rows:
            try:
                h = await client.get(f"{r['url']}/health")
                r["health"] = "ok" if h.status_code == 200 else f"loading ({h.status_code})"
            except Exception:
                r["health"] = "unreachable"
    return rows


class ManualEndpoint(BaseModel):
    node_name: str
    alias: str
    url: str
    flags: str = ""


@app.post("/api/cluster/endpoints/manual")
def api_add_manual_endpoint(ep: ManualEndpoint):
    port_match = re.search(r":(\d+)", ep.url)
    port = int(port_match.group(1)) if port_match else 8081
    conn = get_db()
    conn.execute(
        """INSERT OR REPLACE INTO endpoints
           (node_name, alias, model_file, url, port, container_name, flags, status)
           VALUES (?, ?, ?, ?, ?, ?, ?, 'running')""",
        (ep.node_name, ep.alias, ep.alias, ep.url.rstrip("/"), port, f"llama-{port}", ep.flags),
    )
    conn.commit()
    conn.close()
    return {"status": "registered"}


# =====================================================================
# HUGGING FACE GGUF RESEARCHER & REMOTE DOWNLOAD DISPATCH
# =====================================================================
@app.get("/api/hf/search")
def api_hf_search(q: str = "GGUF", limit: int = 15):
    api = HfApi(token=HF_TOKEN or None)
    models = api.list_models(search=q, filter="gguf", sort="downloads", direction=-1, limit=limit)
    return [
        {
            "id": m.id,
            "downloads": getattr(m, "downloads", 0),
            "likes": getattr(m, "likes", 0),
        }
        for m in models
    ]


@app.get("/api/hf/inspect")
async def api_hf_inspect(repo_id: str):
    api = HfApi(token=HF_TOKEN or None)
    info = api.model_info(repo_id=repo_id, files_metadata=True)
    nodes = await api_cluster_nodes()

    ggufs = []
    for s in info.siblings or []:
        if s.rfilename.endswith(".gguf"):
            size_gb = round((s.size or 0) / (1024**3), 2)
            req_ram = round(size_gb + 1.5, 2)
            node_fit = {}
            for n in nodes:
                avail = n.get("hardware", {}).get("avail_ram_gb", 0)
                if not n.get("online"):
                    node_fit[n["name"]] = "OFFLINE"
                elif avail >= req_ram + 2.0:
                    node_fit[n["name"]] = f"OPTIMAL ({avail}GB free)"
                elif avail >= req_ram:
                    node_fit[n["name"]] = f"TIGHT ({avail}GB free)"
                else:
                    node_fit[n["name"]] = f"OOM RISK (needs {req_ram}GB, has {avail}GB)"
            ggufs.append({
                "filename": s.rfilename,
                "size_gb": size_gb,
                "est_ram_gb": req_ram,
                "node_fit": node_fit,
            })
    return {"repo_id": repo_id, "files": ggufs}


class ClusterDownloadReq(BaseModel):
    node_name: str
    repo_id: str
    filename: str
    mmproj_file: Optional[str] = None


@app.post("/api/cluster/download")
async def api_cluster_download(req: ClusterDownloadReq):
    conn = get_db()
    node = conn.execute("SELECT * FROM nodes WHERE name = ?", (req.node_name,)).fetchone()
    conn.close()
    if not node:
        raise HTTPException(404, "Node not found")
    async with httpx.AsyncClient(timeout=15.0) as client:
        r = await client.post(
            f"{node['agent_url']}/api/local/download",
            json={
                "repo_id": req.repo_id,
                "filename": req.filename,
                "mmproj_file": req.mmproj_file,
            },
        )
        return r.json()


# =====================================================================
# ZERO-TIMEOUT OPENAI PROXY & TELEMETRY LOGGER
# =====================================================================
@app.get("/v1/models")
def openai_list_models():
    conn = get_db()
    rows = conn.execute("SELECT * FROM endpoints").fetchall()
    conn.close()
    return {
        "object": "list",
        "data": [
            {
                "id": r["alias"],
                "object": "model",
                "created": int(time.time()),
                "owned_by": r["node_name"],
            }
            for r in rows
        ],
    }


@app.post("/v1/chat/completions")
async def openai_chat_completions(request: Request):
    body = await request.json()
    model_alias = body.get("model")
    stream = body.get("stream", False)

    conn = get_db()
    ep = conn.execute("SELECT * FROM endpoints WHERE alias = ?", (model_alias,)).fetchone()
    conn.close()

    if not ep:
        raise HTTPException(404, f"Model '{model_alias}' is not running on any node.")

    target_url = f"{ep['url']}/v1/chat/completions"
    start_time = time.perf_counter()

    client = httpx.AsyncClient(timeout=None)

    if stream:
        async def event_generator():
            first_token_time = None
            completion_tokens = 0
            prompt_tokens = 0
            status = "completed"
            err_msg = None
            try:
                async with client.stream("POST", target_url, json=body) as resp:
                    if resp.status_code != 200:
                        raw = await resp.aread()
                        status = f"http_{resp.status_code}"
                        err_msg = raw.decode(errors="ignore")
                        yield f"data: {json.dumps({'error': err_msg})}\n\n"
                        return
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        if line.startswith("data: ") and line != "data: [DONE]":
                            if first_token_time is None:
                                first_token_time = time.perf_counter()
                            completion_tokens += 1
                            try:
                                chunk = json.loads(line[6:])
                                if "usage" in chunk and chunk["usage"]:
                                    prompt_tokens = chunk["usage"].get("prompt_tokens", prompt_tokens)
                                    completion_tokens = chunk["usage"].get("completion_tokens", completion_tokens)
                            except Exception:
                                pass
                        yield f"{line}\n\n"
            except Exception as e:
                status = "error"
                err_msg = f"Backend connection failed (possible OOM/crash on {ep['node_name']}): {e}"
                yield f"data: {json.dumps({'error': err_msg})}\n\n"
            finally:
                await client.aclose()
                end_time = time.perf_counter()
                total_sec = round(end_time - start_time, 2)
                ttft = round((first_token_time - start_time), 2) if first_token_time else total_sec
                gen_sec = max(0.01, end_time - (first_token_time or start_time))
                tps = round(completion_tokens / gen_sec, 2)
                c = get_db()
                c.execute(
                    """INSERT INTO experiments
                       (node_name, model_alias, flags, prompt_tokens, completion_tokens, ttft_sec, total_sec, tokens_per_sec, status, error_detail)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (ep["node_name"], model_alias, ep["flags"], prompt_tokens, completion_tokens, ttft, total_sec, tps, status, err_msg),
                )
                c.commit()
                c.close()

        return StreamingResponse(event_generator(), media_type="text/event-stream")
    else:
        try:
            resp = await client.post(target_url, json=body)
            end_time = time.perf_counter()
            total_sec = round(end_time - start_time, 2)
            data = resp.json()
            usage = data.get("usage", {})
            p_tok = usage.get("prompt_tokens", 0)
            c_tok = usage.get("completion_tokens", 0)
            tps = round(c_tok / max(0.01, total_sec), 2)
            c = get_db()
            c.execute(
                """INSERT INTO experiments
                   (node_name, model_alias, flags, prompt_tokens, completion_tokens, ttft_sec, total_sec, tokens_per_sec, status, error_detail)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'completed', NULL)""",
                (ep["node_name"], model_alias, ep["flags"], p_tok, c_tok, total_sec, total_sec, tps),
            )
            c.commit()
            c.close()
            return JSONResponse(data, status_code=resp.status_code)
        finally:
            await client.aclose()


@app.get("/api/experiments")
def api_experiments():
    conn = get_db()
    rows = [dict(r) for r in conn.execute("SELECT * FROM experiments ORDER BY id DESC LIMIT 100").fetchall()]
    conn.close()
    return rows


@app.get("/", response_class=HTMLResponse)
def index():
    return Path("static/index.html").read_text()
