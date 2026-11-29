"""
Multi-Model Serving Router
============================
A shared inference platform that serves any model registered in the
MLflow Model Registry by name and version. Multiple teams can register
their own models and serve them through this single gateway — the same
pattern used by shared ML platforms at large research institutions.

Endpoints:
  GET  /models                          — list all registered models and their status
  GET  /models/{model_name}             — versions and metadata for one model
  POST /models/{model_name}/predict     — run inference with the Production version
  POST /models/{model_name}/{version}/predict  — run inference with a specific version
  GET  /health                          — platform health
  GET  /metrics                         — Prometheus metrics (all models)

Usage:
    # Start the platform (all services via Docker Compose)
    docker compose up --build

    # Or run standalone
    uvicorn platform.serving.model_router:app --port 8001 --reload

    # List models
    curl http://localhost:8001/models

    # Predict with Production version of a model
    curl -X POST http://localhost:8001/models/manipulation-policy-prod/predict \\
         -H "Content-Type: application/json" \\
         -d '{"observation": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]}'

    # Predict with a specific version (e.g., for A/B testing)
    curl -X POST http://localhost:8001/models/manipulation-policy-prod/2/predict \\
         -H "Content-Type: application/json" \\
         -d '{"observation": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]}'
"""

import os
import sys
import time
from functools import lru_cache
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel
from starlette.responses import Response

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from models import BCPolicy, DiffusionPolicy

from mlflow import MlflowClient
import mlflow

MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
mlflow.set_tracking_uri(MLFLOW_URI)

app = FastAPI(
    title="ML Model Platform",
    description=(
        "Shared multi-model inference platform. Register models in the MLflow "
        "Model Registry and serve them here — no server restart required."
    ),
    version="1.0.0",
)

# ── Prometheus metrics (per-model labels) ──────────────────────────────────────
REQUEST_COUNT = Counter(
    "platform_requests_total",
    "Total prediction requests",
    ["model_name", "version", "status"],
)
LATENCY = Histogram(
    "platform_inference_latency_seconds",
    "Inference latency in seconds",
    ["model_name", "version"],
)

# ── In-process model cache ─────────────────────────────────────────────────────
# Key: (model_name, version_str) → {model, obs_mean, obs_std, policy_type}
_model_cache: Dict[tuple, dict] = {}


# ── Schemas ────────────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    observation: List[float]


class PredictResponse(BaseModel):
    model_name: str
    version: str
    stage: str
    action: List[float]
    policy_type: str
    latency_ms: float


class ModelVersion(BaseModel):
    version: str
    stage: str
    run_id: str
    description: Optional[str] = None


class ModelInfo(BaseModel):
    name: str
    versions: List[ModelVersion]


# ── MLflow helpers ─────────────────────────────────────────────────────────────
def _get_client() -> MlflowClient:
    return MlflowClient(tracking_uri=MLFLOW_URI)


def _resolve_version(client: MlflowClient, model_name: str, version: Optional[str]) -> tuple:
    """
    Resolve a model version string.
    If version is None, return the Production version.
    If version is 'staging', return the latest Staging version.
    Otherwise treat it as an integer version number.
    Returns (version_str, stage, run_id).
    """
    try:
        all_versions = client.search_model_versions(f"name='{model_name}'")
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found: {e}")

    if not all_versions:
        raise HTTPException(status_code=404, detail=f"No versions registered for '{model_name}'")

    if version is None or version.lower() == "production":
        prod = [v for v in all_versions if v.current_stage == "Production"]
        if not prod:
            raise HTTPException(
                status_code=404,
                detail=f"No Production version for '{model_name}'. Promote a version first.",
            )
        mv = max(prod, key=lambda v: int(v.version))
    elif version.lower() == "staging":
        staging = [v for v in all_versions if v.current_stage == "Staging"]
        if not staging:
            raise HTTPException(status_code=404, detail=f"No Staging version for '{model_name}'")
        mv = max(staging, key=lambda v: int(v.version))
    else:
        matched = [v for v in all_versions if v.version == str(version)]
        if not matched:
            raise HTTPException(
                status_code=404,
                detail=f"Version '{version}' not found for '{model_name}'",
            )
        mv = matched[0]

    return mv.version, mv.current_stage, mv.run_id


def _load_model(client: MlflowClient, model_name: str, version: str, run_id: str) -> dict:
    """Download checkpoint artifact and load into memory. Cached by (name, version)."""
    cache_key = (model_name, version)
    if cache_key in _model_cache:
        return _model_cache[cache_key]

    artifact_dir = client.download_artifacts(run_id, "checkpoints")
    ckpt_files = [f for f in os.listdir(artifact_dir) if f.endswith(".pt")]
    if not ckpt_files:
        raise HTTPException(
            status_code=503,
            detail=f"No .pt checkpoint artifact for '{model_name}' v{version}",
        )

    ckpt_path = os.path.join(artifact_dir, ckpt_files[0])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device)

    policy_type = ckpt.get("policy_type", "bc")
    model = BCPolicy() if policy_type == "bc" else DiffusionPolicy()
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    entry = {
        "model": model,
        "obs_mean": ckpt["obs_mean"].to(device),
        "obs_std": ckpt["obs_std"].to(device),
        "policy_type": policy_type,
        "device": device,
    }
    _model_cache[cache_key] = entry
    return entry


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    client = _get_client()
    try:
        # Probe MLflow connectivity
        client.search_registered_models(max_results=1)
        mlflow_ok = True
    except Exception:
        mlflow_ok = False
    return {
        "status": "ok",
        "mlflow_connected": mlflow_ok,
        "models_cached": len(_model_cache),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/models", response_model=List[ModelInfo])
def list_models():
    """List all registered models and their versions with stage information."""
    client = _get_client()
    try:
        registered = client.search_registered_models()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Cannot reach MLflow: {e}")

    result = []
    for rm in registered:
        versions = client.search_model_versions(f"name='{rm.name}'")
        result.append(ModelInfo(
            name=rm.name,
            versions=[
                ModelVersion(
                    version=v.version,
                    stage=v.current_stage,
                    run_id=v.run_id,
                    description=v.description,
                )
                for v in sorted(versions, key=lambda v: int(v.version), reverse=True)
            ],
        ))
    return result


@app.get("/models/{model_name}", response_model=ModelInfo)
def get_model(model_name: str):
    """Get version history and metadata for a single registered model."""
    client = _get_client()
    try:
        versions = client.search_model_versions(f"name='{model_name}'")
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))
    if not versions:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
    return ModelInfo(
        name=model_name,
        versions=[
            ModelVersion(
                version=v.version,
                stage=v.current_stage,
                run_id=v.run_id,
                description=v.description,
            )
            for v in sorted(versions, key=lambda v: int(v.version), reverse=True)
        ],
    )


def _run_inference(model_name: str, version_str: Optional[str]) -> Any:
    """Shared inference logic used by both predict endpoints."""
    client = _get_client()
    resolved_version, stage, run_id = _resolve_version(client, model_name, version_str)
    entry = _load_model(client, model_name, resolved_version, run_id)
    return resolved_version, stage, entry


@app.post("/models/{model_name}/predict", response_model=PredictResponse)
def predict_production(model_name: str, req: PredictRequest):
    """Run inference with the Production version of a registered model."""
    return _predict(model_name, None, req)


@app.post("/models/{model_name}/{version}/predict", response_model=PredictResponse)
def predict_version(model_name: str, version: str, req: PredictRequest):
    """Run inference with a specific model version (supports A/B testing and canary evaluation)."""
    return _predict(model_name, version, req)


def _predict(model_name: str, version_str: Optional[str], req: PredictRequest) -> PredictResponse:
    if len(req.observation) != 8:
        raise HTTPException(status_code=400, detail="observation must have exactly 8 elements")

    resolved_version, stage, entry = _run_inference(model_name, version_str)

    device = entry["device"]
    obs_t = torch.tensor(req.observation, dtype=torch.float32, device=device).unsqueeze(0)
    obs_t = (obs_t - entry["obs_mean"]) / entry["obs_std"]

    t0 = time.perf_counter()
    with LATENCY.labels(model_name=model_name, version=resolved_version).time():
        with torch.no_grad():
            action = entry["model"].act(obs_t).cpu().numpy()[0]
    latency_ms = (time.perf_counter() - t0) * 1000

    REQUEST_COUNT.labels(model_name=model_name, version=resolved_version, status="success").inc()

    return PredictResponse(
        model_name=model_name,
        version=resolved_version,
        stage=stage,
        action=action.tolist(),
        policy_type=entry["policy_type"],
        latency_ms=latency_ms,
    )
