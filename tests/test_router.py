"""Multi-model router: resolution, A/B versions, caching, metrics, error handling."""
import math

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from mlflow import MlflowClient

from mlplatform.serving import model_router as router
from tests.conftest import register_version

OBS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


@pytest.fixture()
def api(mlflow_env, monkeypatch):
    monkeypatch.setenv("RESOLVE_TTL_SECONDS", "0")
    router.clear_caches()
    return TestClient(router.app)


@pytest.fixture()
def two_versions(mlflow_env):
    client = MlflowClient()
    name = f"router-{id(client)}-{len(client.search_registered_models())}"
    v1 = register_version(client, name, loss=1e-4, seed=1, stage="Production")
    v2 = register_version(client, name, loss=1e-4, seed=2, stage="Staging")  # different weights
    # SQL-backed MLflow stores return int versions; the API always speaks strings.
    from types import SimpleNamespace as NS

    return client, name, NS(version=str(v1.version)), NS(version=str(v2.version))


def metric(text, name, **labels):
    for line in text.splitlines():
        if line.startswith(name + "{") and all(f'{k}="{v}"' in line for k, v in labels.items()):
            return float(line.rsplit(" ", 1)[1])
    return 0.0


def test_health_does_not_need_registry(api):
    assert api.get("/health").json()["status"] == "ok"


def test_ready_ok_and_unready_when_registry_down(api, monkeypatch):
    assert api.get("/ready").status_code == 200
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")  # nothing listens here
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    assert api.get("/ready").status_code == 503


def test_list_and_get_models(api, two_versions):
    _, name, v1, v2 = two_versions
    names = [m["name"] for m in api.get("/models").json()]
    assert name in names
    info = api.get(f"/models/{name}").json()
    assert {(v["version"], v["stage"]) for v in info["versions"]} == {
        (v1.version, "Production"),
        (v2.version, "Staging"),
    }
    assert api.get("/models/nope").status_code == 404


def test_production_vs_specific_version_gives_ab_behaviour(api, two_versions):
    _, name, v1, v2 = two_versions
    prod = api.post(f"/models/{name}/predict", json={"observation": OBS}).json()
    a = api.post(f"/models/{name}/{v1.version}/predict", json={"observation": OBS}).json()
    b = api.post(f"/models/{name}/{v2.version}/predict", json={"observation": OBS}).json()
    staging = api.post(f"/models/{name}/staging/predict", json={"observation": OBS}).json()
    assert prod["version"] == v1.version and prod["stage"] == "Production"
    assert prod["action"] == a["action"]
    assert b["version"] == v2.version and staging["version"] == v2.version
    assert a["action"] != b["action"]  # different weights, different action


def test_promotion_takes_effect_for_unversioned_route(api, two_versions):
    client, name, v1, v2 = two_versions
    before = api.post(f"/models/{name}/predict", json={"observation": OBS}).json()["version"]
    client.transition_model_version_stage(name, v2.version, stage="Production", archive_existing_versions=True)
    after = api.post(f"/models/{name}/predict", json={"observation": OBS}).json()["version"]
    assert (before, after) == (v1.version, v2.version)


def test_input_validation(api, two_versions):
    _, name, *_ = two_versions
    assert api.post(f"/models/{name}/predict", json={"observation": [1.0]}).status_code == 400
    assert api.post(f"/models/{name}/predict", json={"observation": "x"}).status_code == 422
    with pytest.raises(HTTPException) as e:
        router._predict(name, None, router.PredictRequest(observation=[math.nan] * 8))
    assert e.value.status_code == 400


def test_unknown_model_and_version_are_404(api, two_versions):
    _, name, *_ = two_versions
    assert api.post("/models/ghost/predict", json={"observation": OBS}).status_code == 404
    assert api.post(f"/models/{name}/999/predict", json={"observation": OBS}).status_code == 404


def test_errors_are_counted_without_label_cardinality_explosion(api, two_versions):
    _, name, v1, _ = two_versions
    api.post(f"/models/{name}/predict", json={"observation": OBS})
    for i in range(3):
        api.post(f"/models/random-name-{i}/predict", json={"observation": OBS})
    text = api.get("/metrics").text
    assert metric(text, "platform_requests_total", model_name=name, version=v1.version, status="success") >= 1
    assert metric(text, "platform_requests_total", model_name="unknown", version="unknown", status="error") >= 3
    assert "random-name-" not in text  # client-chosen names never become label values


def test_model_cache_is_lru_bounded(api, two_versions, monkeypatch):
    _, name, v1, v2 = two_versions
    monkeypatch.setenv("MODEL_CACHE_SIZE", "1")
    api.post(f"/models/{name}/{v1.version}/predict", json={"observation": OBS})
    api.post(f"/models/{name}/{v2.version}/predict", json={"observation": OBS})
    assert len(router._model_cache) == 1
    assert (name, v2.version) in router._model_cache


def test_resolution_is_cached_within_ttl(api, two_versions, monkeypatch):
    client, name, v1, v2 = two_versions
    monkeypatch.setenv("RESOLVE_TTL_SECONDS", "60")
    router.clear_caches()
    assert api.post(f"/models/{name}/predict", json={"observation": OBS}).json()["version"] == v1.version
    client.transition_model_version_stage(name, v2.version, stage="Production", archive_existing_versions=True)
    # inside the TTL window the cached resolution is still served
    assert api.post(f"/models/{name}/predict", json={"observation": OBS}).json()["version"] == v1.version
    router.clear_caches()
    assert api.post(f"/models/{name}/predict", json={"observation": OBS}).json()["version"] == v2.version
