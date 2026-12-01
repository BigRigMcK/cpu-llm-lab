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
    "image": ["image-text-to-text", "text-to-image", "image-to-text"],
    "video": ["video-text-to-text", "text-to-video", "image-to-video"],
}

MODALITY_FALLBACK_QUERIES = {
    "chat": ["instruct gguf", "chat gguf"],
    "image": ["vision gguf", "vl gguf", "flux gguf"],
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
            if not fname.
