"""Modal T4 GPU Service for 2027-01 V3 Delivery (`G62_FULL + G44_PIT_Veto10`) & C2-Enhanced Fusion.

Bakes all 13 frozen weight artifacts directly into the Modal GPU container image:
- 11 `G62` artifacts (`g62_models.pt`, `g62_summary.json`, 3 CatBoost `.cbm`, 3 XGBoost `.ubj`, 3 LightGBM `.txt`)
- `g44_pit_veto_heads.npz` (causal G44 PIT distress veto heads)
- `head_val_alpha1e4.npy` (512d hidden-state ridge head for C2-Enhanced fusion)

Exposes `/health`, `/predict-v3`, and `/fuse-c2-enhanced` on a T4 GPU container with 15s scaledown-to-zero.
"""

import os
from pathlib import Path
from typing import Any

import modal

APP_NAME = "kronos-v3-delivery-inference"
REMOTE_WEIGHTS_ROOT = Path("/opt/kronos/v3_weights")

_RESOLVED = Path(__file__).resolve()
REPO_ROOT = _RESOLVED.parents[2] if len(_RESOLVED.parents) > 2 else _RESOLVED.parent
G62_LOCAL_DIR = REPO_ROOT / "scratch" / "gpu_alpha_g62_out"
G44_LOCAL_PATH = REPO_ROOT / "deploy" / "oracle-kronos" / "g44_pit_veto_heads.npz"
VAL1E4_LOCAL_PATH = REPO_ROOT / "deploy" / "oracle-kronos" / "head_val_alpha1e4.npy"

SECRET_NAME = os.getenv("MODAL_KRONOS_SECRET_NAME", "kronos-inference-secret").strip()
SECRETS = [modal.Secret.from_name(SECRET_NAME)] if SECRET_NAME else []

G62_REQUIRED_FILES = (
    "g62_models.pt",
    "g62_summary.json",
    "g62_cb_cvar10.cbm",
    "g62_cb_nowhip10.cbm",
    "g62_cb_d1_cvar.cbm",
    "g62_xgb_cvar10_l2.ubj",
    "g62_xgb_cvar10_huber.ubj",
    "g62_xgb_d1_cvar.ubj",
    "g62_lgb_cvar10_l2.txt",
    "g62_lgb_cvar10_huber.txt",
    "g62_lgb_d1_cvar.txt",
)


def _build_v3_image() -> modal.Image:
    img = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch==2.5.1",
            "lightgbm>=4.5.0",
            "xgboost>=2.1.0",
            "catboost>=1.2.7",
            "numpy>=1.26.0",
            "pandas>=2.2.0",
            "fastapi>=0.115.0",
            "pydantic>=2.9.0",
        )
        .add_local_dir(REPO_ROOT / "model", remote_path="/app/model")
        .add_local_dir(REPO_ROOT / "serverless", remote_path="/app/serverless")
        .add_local_dir(
            REPO_ROOT / "finetune" / "gpu_alpha",
            remote_path="/app/finetune/gpu_alpha",
            ignore=["build", "__pycache__", "*.pyc", "*.pyo", "kernel_build*"],
        )
    )
    if G44_LOCAL_PATH.is_file():
        img = img.add_local_file(G44_LOCAL_PATH, remote_path=str(REMOTE_WEIGHTS_ROOT / "g44_pit_veto_heads.npz"))
    if VAL1E4_LOCAL_PATH.is_file():
        img = img.add_local_file(VAL1E4_LOCAL_PATH, remote_path=str(REMOTE_WEIGHTS_ROOT / "head_val_alpha1e4.npy"))
    for fname in G62_REQUIRED_FILES:
        fpath = G62_LOCAL_DIR / fname
        if fpath.is_file():
            img = img.add_local_file(fpath, remote_path=str(REMOTE_WEIGHTS_ROOT / "g62" / fname))
    return img


image = _build_v3_image()
app = modal.App(APP_NAME)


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
    timeout=300,
    secrets=SECRETS,
)
class V3DeliveryModalService:
    @modal.enter()
    def startup(self) -> None:
        import sys

        for p in ("/app", "/app/finetune/gpu_alpha"):
            if p not in sys.path:
                sys.path.insert(0, p)
        from serverless.v3_delivery import V3DeliveryEngine

        self.engine = V3DeliveryEngine.from_weights_dir(
            REMOTE_WEIGHTS_ROOT,
            gpu_alpha_dir=Path("/app/finetune/gpu_alpha"),
            device_str="cuda:0",
        )

    @modal.asgi_app()
    def web(self) -> Any:
        from fastapi import Body, FastAPI, Header, HTTPException
        from serverless.v3_delivery import V3RequestError

        api = FastAPI(title="Kronos V3 Delivery & C2-Enhanced Modal GPU API", version="3.0.0")

        @api.get("/health")
        def health() -> dict[str, Any]:
            return {
                "app": APP_NAME,
                **self.engine.health_info(),
            }

        @api.post("/predict-v3")
        async def predict_v3(
            payload: dict = Body(...),
            authorization: str | None = Header(default=None),
        ) -> dict[str, Any]:
            _check_bearer(authorization)
            if not isinstance(payload, dict):
                raise HTTPException(status_code=400, detail="JSON object body required")
            try:
                return self.engine.predict_v3_cross_section(payload)
            except V3RequestError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        @api.post("/fuse-c2-enhanced")
        async def fuse_c2_enhanced(
            payload: dict = Body(...),
            authorization: str | None = Header(default=None),
        ) -> dict[str, Any]:
            _check_bearer(authorization)
            if not isinstance(payload, dict):
                raise HTTPException(status_code=400, detail="JSON object body required")
            try:
                return self.engine.fuse_c2_enhanced_cross_section(payload)
            except V3RequestError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        return api


if __name__ == "__main__":
    print("Deploy with: modal deploy deploy/modal/modal_app_v3_delivery.py --strategy recreate")
