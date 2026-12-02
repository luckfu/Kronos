"""Standalone Modal Canary Service for Dual-Core V2 (C2 512d + Mini/FT-Mini 256d, Zero Base/PTS).

Completely isolated from live V1 (`deploy/modal/modal_app.py` / `kronos-beta-v1-2-inference`).
Exposes `/health`, `/extract-batch`, and `/predict-v2-batch` on a canary T4 endpoint.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import modal

APP_NAME = "kronos-dual-core-v2-canary"
MODEL_C2_DIR = Path("/models/c2")
MODEL_MINI_DIR = Path("/models/mini")
TOK_BASE_DIR = Path("/models/tok-base")
TOK_2K_DIR = Path("/models/tok-2k")
VAULT_VOL_MOUNT = Path("/vol/w2w5-vault")

REPO_ROOT = Path(__file__).resolve().parents[2]
SECRET_NAME = os.getenv("MODAL_KRONOS_SECRET_NAME", "").strip()
SECRETS = [modal.Secret.from_name(SECRET_NAME)] if SECRET_NAME else []


def _download_v2_models() -> None:
    from huggingface_hub import snapshot_download
    from modelscope import snapshot_download as ms_download

    ms_download("luckfu/Kronos-small-0.1-Cosine-C2-Best", local_dir=str(MODEL_C2_DIR))
    snapshot_download("NeoQuasar/Kronos-mini", local_dir=str(MODEL_MINI_DIR))
    snapshot_download("NeoQuasar/Kronos-Tokenizer-base", local_dir=str(TOK_BASE_DIR))
    snapshot_download("NeoQuasar/Kronos-Tokenizer-2k", local_dir=str(TOK_2K_DIR))


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.5.1",
        "einops>=0.8.0",
        "huggingface_hub>=0.26.0",
        "modelscope>=1.20.0",
        "lightgbm>=4.5.0",
        "safetensors>=0.4.5",
        "numpy>=1.26.0",
        "pandas>=2.2.0",
        "fastapi>=0.115.0",
        "pydantic>=2.9.0",
    )
    .run_function(_download_v2_models)
    .add_local_dir(REPO_ROOT / "model", remote_path="/app/model")
    .add_local_dir(REPO_ROOT / "serverless", remote_path="/app/serverless")
    .add_local_file(
        REPO_ROOT / "finetune" / "gpu_alpha" / "g1_multiscale_extract_and_fit.py",
        remote_path="/app/finetune/gpu_alpha/g1_multiscale_extract_and_fit.py",
    )
    .add_local_file(
        REPO_ROOT / "finetune" / "gpu_alpha" / "g1_kaggle_entry.py",
        remote_path="/app/finetune/gpu_alpha/g1_kaggle_entry.py",
    )
    .add_local_file(
        REPO_ROOT / "finetune" / "gpu_alpha" / "g2_rank_finetune.py",
        remote_path="/app/finetune/gpu_alpha/g2_rank_finetune.py",
    )
    .add_local_file(
        REPO_ROOT / "finetune" / "gpu_alpha" / "g26_mini2k_pts_alllayers_entry.py",
        remote_path="/app/finetune/gpu_alpha/g26_mini2k_pts_alllayers_entry.py",
    )
    .add_local_file(
        REPO_ROOT / "finetune" / "gpu_alpha" / "g31_mini_mastery_c2pool_ft_entry.py",
        remote_path="/app/finetune/gpu_alpha/g31_mini_mastery_c2pool_ft_entry.py",
    )
    .add_local_file(
        REPO_ROOT / "finetune" / "gpu_alpha" / "g34_quad_dep_s1s2_logits_entry.py",
        remote_path="/app/finetune/gpu_alpha/g34_quad_dep_s1s2_logits_entry.py",
    )
    .add_local_file(
        REPO_ROOT / "finetune" / "gpu_alpha" / "g37_quad_to_light_distill_entry.py",
        remote_path="/app/finetune/gpu_alpha/g37_quad_to_light_distill_entry.py",
    )
    .add_local_file(
        REPO_ROOT / "finetune" / "gpu_alpha" / "g39_tailshield_fwd_light_distill_entry.py",
        remote_path="/app/finetune/gpu_alpha/g39_tailshield_fwd_light_distill_entry.py",
    )
    .add_local_file(
        REPO_ROOT / "finetune" / "gpu_alpha" / "g40_mini_tailaware_gentle_ft_entry.py",
        remote_path="/app/finetune/gpu_alpha/g40_mini_tailaware_gentle_ft_entry.py",
    )
    .add_local_file(
        REPO_ROOT / "finetune" / "gpu_alpha" / "short_probe_common.py",
        remote_path="/app/finetune/gpu_alpha/short_probe_common.py",
    )
    .add_local_file(
        REPO_ROOT / "finetune" / "gpu_alpha" / "wave4_common.py",
        remote_path="/app/finetune/gpu_alpha/wave4_common.py",
    )
)

app = modal.App(APP_NAME)
vault_volume = modal.Volume.from_name("kronos-w2w5-frozen-weights-vault", create_if_missing=True)


def _check_bearer(authorization: str | None) -> None:
    expected = os.getenv("KRONOS_API_KEY", "").strip()
    if not expected:
        return
    if authorization != f"Bearer {expected}":
        from fastapi import HTTPException

        raise HTTPException(status_code=401, detail="Unauthorized")


@app.cls(
    image=image,
    gpu="T4",
    scaledown_window=15,
    volumes={str(VAULT_VOL_MOUNT): vault_volume},
    secrets=SECRETS,
)
class DualCoreV2CanaryService:
    @modal.enter()
    def startup(self) -> None:
        import sys

        if "/app" not in sys.path:
            sys.path.insert(0, "/app")
        from serverless.dual_core_v2 import DualCoreEngineV2

        vault_dir = VAULT_VOL_MOUNT if (VAULT_VOL_MOUNT / "VAULT_MANIFEST.json").is_file() else None
        self.engine = DualCoreEngineV2.from_local_checkpoints(
            c2_dir=MODEL_C2_DIR,
            mini_dir=MODEL_MINI_DIR,
            tok_base_dir=TOK_BASE_DIR,
            tok2k_dir=TOK_2K_DIR,
            vault_dir=vault_dir,
            device_str="cuda:0",
            load_g37=False,
            load_g39=True,
            load_g40=True,
        )

    @modal.asgi_app()
    def web(self) -> Any:
        from fastapi import FastAPI, Header, HTTPException, Request

        api = FastAPI(title="Kronos Dual-Core V2 Canary API", version="2.0.0")

        @api.get("/health")
        def health() -> dict[str, Any]:
            return {
                "status": "ok",
                "app": APP_NAME,
                "schema_version": 2,
                "loaded_profiles": sorted(self.engine.extractors.keys()),
                "loaded_heads": len(self.engine.linear_heads),
                "zero_base_pts": True,
            }

        @api.post("/extract-batch")
        async def extract_batch(request: Request, authorization: str | None = Header(default=None)) -> dict[str, Any]:
            _check_bearer(authorization)
            payload = await request.json()
            if not isinstance(payload, dict):
                raise HTTPException(status_code=400, detail="Body must be a JSON object")
            payload["return_features"] = True
            try:
                return self.engine.predict_v2_batch(payload)
            except (KeyError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        @api.post("/predict-v2-batch")
        async def predict_v2_batch(request: Request, authorization: str | None = Header(default=None)) -> dict[str, Any]:
            _check_bearer(authorization)
            payload = await request.json()
            if not isinstance(payload, dict):
                raise HTTPException(status_code=400, detail="Body must be a JSON object")
            try:
                return self.engine.predict_v2_batch(payload)
            except (KeyError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        return api
