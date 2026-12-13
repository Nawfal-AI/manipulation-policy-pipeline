"""
Multi-Model Serving Router
==========================
A shared inference gateway that serves any model registered in the MLflow
Model Registry by name and version. Teams register models; the router
resolves, loads, caches and serves them without a restart.

Endpoints
---------
  GET  /models                              all registered models + stages
  GET  /models/{name}                       versions and metadata of one model
  POST /models/{name}/predict               inference with the Production version
  POST /models/{name}/{version}/predict     inference with a specific version
                                            ("staging" and integers accepted; use for A/B and canaries)
  GET  /health                              liveness (process is up)
  GET  /ready                               readiness (registry reachable)
  GET  /metrics                             Prometheus metrics for every model

Operational behaviour
---------------------
* Stage -> version resolution is cached for ``RESOLVE_TTL_SECONDS`` (default
  10 s) so a request does not pay an MLflow round trip, while a promotion or
  rollback still takes effect within that window.
* Loaded models live in an LRU cache of ``MODEL_CACHE_SIZE`` entries (default
  8) guarded by a lock, so a burst of requests for a cold model loads it once
  and an unbounded number of registered models cannot exhaust memory.
* Failures are counted, not just successes (``status="error"``), and the
  ``model_name`` label is only set for names that resolved, so a client cannot
  create unbounded metric cardinality by requesting random model names.

Run
---
    uvicorn mlplatform.serving.model_router:app --port 8001
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import torch
from fastapi import FastAPI, HTTPException
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel
from starlette.responses import Response

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from models import BCPolicy, DiffusionPolicy  # noqa: E402

# MLflow's HTTP client retries 7 times with exponential backoff by default (minutes of
# blocking when the tracking server is down). A readiness probe or a request must fail fast,
# so bound the retry budget unless the operator has set their own.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR", "0.5")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")

from mlflow import MlflowClient  # noqa: E402

OBS_DIM = 8

app = FastAPI(
    title="ML Model Platform",
    description=(
        "Shared multi-model inference platform. Register models in the MLflow "
        "Model Registry and serve them here - no server restart required."
    ),
    version="1.1.0",
)


# ── Configuration (read at call time so tests and operators can change it) ─────
def _tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")


def _resolve_ttl() -> float:
    return float(os.environ.get("RESOLVE_TTL_SECONDS", "10"))


def _cache_size() -> int:
    return int(os.environ.get("MODEL_CACHE_SIZE", "8"))


# ── Prometheus metrics ─────────────────────────────────────────────────────────
REQUEST_COUNT = Counter(
    "platform_requests_total", "Prediction requests", ["model_name", "version", "status"]
)
LATENCY = Histogram(
    "platform_inference_latency_seconds",
    "Model forward-pass latency in seconds",
    ["model_name", "version"],
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
REQUEST_LATENCY = Histogram(
    "platform_request_duration_seconds",
    "End-to-end prediction request time (resolve + load + inference)",
    ["status"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
INFLIGHT = Gauge("platform_inflight_requests", "Prediction requests currently being served")
MODEL_LOAD_SECONDS = Histogram(
    "platform_model_load_seconds", "Time to download and load a model version", ["model_name"]
)
MODELS_CACHED = Gauge("platform_models_cached", "Model versions held in the in-process cache")
REGISTRY_ERRORS = Counter("platform_registry_errors_total", "Failed calls to the MLflow registry")

# ── Caches ─────────────────────────────────────────────────────────────────────
_model_cache: "OrderedDict[Tuple[str, str], dict]" = OrderedDict()
_cache_lock = threading.Lock()
_load_locks: Dict[Tuple[str, str], threading.Lock] = {}
_resolve_cache: Dict[Tuple[str, str], Tuple[float, Tuple[str, str, str]]] = {}


def clear_caches() -> None:
    """Drop all cached state (used by tests and by an operator-triggered reload)."""
    with _cache_lock:
        _model_cache.clear()
        _load_locks.clear()
        _resolve_cache.clear()
    MODELS_CACHED.set(0)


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
    return MlflowClient(tracking_uri=_tracking_uri())


def _search_versions(client: MlflowClient, model_name: str):
    try:
        return client.search_model_versions(f"name='{model_name}'")
    except Exception as e:  # registry unreachable or malformed name
        REGISTRY_ERRORS.inc()
        raise HTTPException(status_code=503, detail=f"Model registry unavailable: {e}")


def _resolve_version(client: MlflowClient, model_name: str, version: Optional[str]) -> Tuple[str, str, str]:
    """Return (version, stage, run_id). ``None``/"production" -> Production, "staging" -> Staging."""
    key = (model_name, (version or "production").lower())
    ttl = _resolve_ttl()
    now = time.monotonic()
    hit = _resolve_cache.get(key)
    if hit and ttl > 0 and now - hit[0] < ttl:
        return hit[1]

    versions = _search_versions(client, model_name)
    if not versions:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")

    want = key[1]
    if want in ("production", "staging"):
        stage = want.capitalize()
        pool = [v for v in versions if v.current_stage == stage]
        if not pool:
            hint = " Promote a version first." if stage == "Production" else ""
            raise HTTPException(status_code=404, detail=f"No {stage} version for '{model_name}'.{hint}")
        mv = max(pool, key=lambda v: int(v.version))
    else:
        matched = [v for v in versions if str(v.version) == str(version)]
        if not matched:
            raise HTTPException(status_code=404, detail=f"Version '{version}' not found for '{model_name}'")
        mv = matched[0]

    # SQL-backed MLflow stores return int versions, REST stores return str: normalise.
    resolved = (str(mv.version), mv.current_stage, mv.run_id)
    _resolve_cache[key] = (now, resolved)
    return resolved


def _load_model(client: MlflowClient, model_name: str, version: str, run_id: str) -> dict:
    """Load a checkpoint into the LRU cache. Concurrent callers for one key load it once."""
    key = (model_name, version)
    with _cache_lock:
        if key in _model_cache:
            _model_cache.move_to_end(key)
            return _model_cache[key]
        load_lock = _load_locks.setdefault(key, threading.Lock())

    with load_lock:
        with _cache_lock:
            if key in _model_cache:
                _model_cache.move_to_end(key)
                return _model_cache[key]

        t0 = time.perf_counter()
        try:
            artifact_dir = client.download_artifacts(run_id, "checkpoints")
        except Exception as e:
            REGISTRY_ERRORS.inc()
            raise HTTPException(status_code=503, detail=f"Cannot fetch artifacts for '{model_name}' v{version}: {e}")
        ckpts = sorted(f for f in os.listdir(artifact_dir) if f.endswith(".pt"))
        if not ckpts:
            raise HTTPException(status_code=503, detail=f"No .pt checkpoint for '{model_name}' v{version}")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(os.path.join(artifact_dir, ckpts[0]), map_location=device)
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
        MODEL_LOAD_SECONDS.labels(model_name=model_name).observe(time.perf_counter() - t0)

        with _cache_lock:
            _model_cache[key] = entry
            while len(_model_cache) > _cache_size():
                _model_cache.popitem(last=False)
            MODELS_CACHED.set(len(_model_cache))
        return entry


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    """Liveness: the process is serving requests. Does not depend on MLflow."""
    return {
        "status": "ok",
        "models_cached": len(_model_cache),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


@app.get("/ready")
def ready():
    """Readiness: the registry is reachable, so new models can be resolved."""
    try:
        _get_client().search_registered_models(max_results=1)
    except Exception as e:
        REGISTRY_ERRORS.inc()
        raise HTTPException(status_code=503, detail=f"MLflow unreachable: {e}")
    return {"status": "ready", "mlflow_connected": True}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def _to_info(name: str, versions) -> ModelInfo:
    return ModelInfo(
        name=name,
        versions=[
            ModelVersion(version=str(v.version), stage=v.current_stage, run_id=v.run_id, description=v.description)
            for v in sorted(versions, key=lambda v: int(v.version), reverse=True)
        ],
    )


@app.get("/models", response_model=List[ModelInfo])
def list_models():
    """List all registered models and their versions with stage information."""
    client = _get_client()
    try:
        registered = client.search_registered_models()
        return [_to_info(rm.name, client.search_model_versions(f"name='{rm.name}'")) for rm in registered]
    except Exception as e:
        REGISTRY_ERRORS.inc()
        raise HTTPException(status_code=503, detail=f"Cannot reach MLflow: {e}")


@app.get("/models/{model_name}", response_model=ModelInfo)
def get_model(model_name: str):
    """Version history and metadata for a single registered model."""
    versions = _search_versions(_get_client(), model_name)
    if not versions:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
    return _to_info(model_name, versions)


@app.post("/models/{model_name}/predict", response_model=PredictResponse)
def predict_production(model_name: str, req: PredictRequest):
    """Inference with the Production version of a registered model."""
    return _predict(model_name, None, req)


@app.post("/models/{model_name}/{version}/predict", response_model=PredictResponse)
def predict_version(model_name: str, version: str, req: PredictRequest):
    """Inference with a specific version (A/B testing, canaries, shadow evaluation)."""
    return _predict(model_name, version, req)


def _predict(model_name: str, version_str: Optional[str], req: PredictRequest) -> PredictResponse:
    started = time.perf_counter()
    INFLIGHT.inc()
    resolved_name, resolved_version = "unknown", "unknown"
    try:
        if len(req.observation) != OBS_DIM:
            raise HTTPException(status_code=400, detail=f"observation must have exactly {OBS_DIM} elements")
        if not all(math.isfinite(x) for x in req.observation):
            raise HTTPException(status_code=400, detail="observation contains NaN or infinity")

        client = _get_client()
        version, stage, run_id = _resolve_version(client, model_name, version_str)
        resolved_name, resolved_version = model_name, version  # safe labels: the model exists
        entry = _load_model(client, model_name, version, run_id)

        device = entry["device"]
        obs_t = torch.tensor(req.observation, dtype=torch.float32, device=device).unsqueeze(0)
        obs_t = (obs_t - entry["obs_mean"]) / entry["obs_std"]

        t0 = time.perf_counter()
        with torch.no_grad():
            action = entry["model"].act(obs_t).cpu().numpy()[0]
        infer_s = time.perf_counter() - t0
        LATENCY.labels(model_name=model_name, version=version).observe(infer_s)

        REQUEST_COUNT.labels(model_name=model_name, version=version, status="success").inc()
        REQUEST_LATENCY.labels(status="success").observe(time.perf_counter() - started)
        return PredictResponse(
            model_name=model_name,
            version=version,
            stage=stage,
            action=action.tolist(),
            policy_type=entry["policy_type"],
            latency_ms=infer_s * 1000,
        )
    except HTTPException:
        REQUEST_COUNT.labels(model_name=resolved_name, version=resolved_version, status="error").inc()
        REQUEST_LATENCY.labels(status="error").observe(time.perf_counter() - started)
        raise
    finally:
        INFLIGHT.dec()
