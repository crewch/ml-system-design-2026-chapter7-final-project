import threading
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import evaluate, pipeline, train
from src.common import quick_config
from src.generate import HIDDEN, assemble
from src.service import EventStore, ForecastService, Rejected, create_app


@pytest.fixture(scope="session")
def cfg():
    return quick_config()


@pytest.fixture(scope="session")
def result(cfg):
    return pipeline.analyse(cfg)


@pytest.fixture(scope="session")
def df(result):
    return result["df"]


def request_for(row):
    return {"order_id": int(row.order_id), "distance_km": float(row.distance_km), "warehouse_id": int(row.warehouse_id)}


class SlowStore:
    def __init__(self, gate, value=(0.5, 0.0)):
        self.gate = gate
        self.value = value
        self.calls = 0

    def snapshot(self, warehouse_id, as_of):
        self.calls += 1
        self.gate.wait(timeout=5)
        return self.value


def test_late_arrival_does_not_change_past_forecast(df, result, cfg):
    cutoff = df.event_time.quantile(0.3).ceil("h") + pd.Timedelta(minutes=1)
    past = df[df.event_time <= cutoff].reset_index()
    full = assemble(past, result["load_events"], result["rain_events"], regions=cfg["regions"])
    limited = assemble(past, result["load_events"], result["rain_events"], as_of=cutoff, regions=cfg["regions"])
    late = (result["load_events"].event_time <= cutoff) & (result["load_events"].arrival_time > cutoff)
    assert late.sum() > 0
    columns = ["load_raw", "load", "rain", "load_missing", "rain_missing"]
    pd.testing.assert_frame_equal(full[columns], limited[columns])
    assert (full.index.to_numpy() == past.order_id.to_numpy()).all() and len(full) == len(past)


def test_hidden_fields_stay_out_of_features(df):
    assert not set(train.FEATURES) & set(HIDDEN)
    assert set(train.FEATURES) <= set(df.columns)
    assert df.index.is_unique


def test_splits_respect_label_maturity(df, cfg):
    bounds = cfg["period_days"]
    end = pd.Timestamp(cfg["start"]) + pd.Timedelta(days=bounds["train"], hours=cfg["cohort_close_hours"])
    part = df[df.day < bounds["train"]]
    ready, excluded = part[part.label_ready_at <= end], part[part.label_ready_at > end]
    assert excluded.empty and len(ready) == len(part)
    early = end - pd.Timedelta(hours=cfg["cohort_close_hours"] - 24)
    immature = part[part.label_ready_at > early]
    assert len(immature) > 0 and len(part) - len(immature) > 0
    table = evaluate.cohort_table(part, part.actual_hours.to_numpy(), early, cfg["cohort_close_hours"])
    assert set(table.status) == {"ready", "immature"}
    assert not table[table.status == "immature"].in_denominator.any()
    overall = evaluate.overall_mae(table, part, part.actual_hours.to_numpy())
    assert overall["mae"] == pytest.approx(0.0, abs=1e-9) and 0 < overall["n"] < len(part)


def test_feature_permutation_keeps_prediction(df, result):
    rows = df.iloc[:300]
    base = train.predict(result["chosen"]["model"], rows)
    shuffled = rows[train.FEATURES[::-1]]
    assert np.abs(train.predict(result["chosen"]["model"], shuffled) - base).max() < 1e-9


def test_service_parity_with_offline(df, result, cfg):
    store = EventStore(result["load_events"], result["rain_events"], cfg["regions"])
    service = ForecastService(result["chosen"], store, cache_ttl_s=0.0)
    rows = df.iloc[1000:1100].reset_index()
    offline = train.predict(result["chosen"]["model"], rows)
    online = [service.predict(request_for(row), row.event_time)["forecast_hours"] for row in rows.itertuples()]
    assert np.abs(np.asarray(online) - offline).max() < 1e-3


def test_service_rejects_bad_requests(result):
    service = ForecastService(result["chosen"], SlowStore(threading.Event()))
    good = {"order_id": 1, "distance_km": 100.0, "warehouse_id": 3}
    with pytest.raises(Rejected, match="missing"):
        service.predict({**good, "distance_km": None}, pd.Timestamp("2026-04-01"))
    with pytest.raises(Rejected, match="not in the model contract"):
        service.predict({**good, "warehouse_id": 10_000}, pd.Timestamp("2026-04-01"))
    with pytest.raises(Rejected, match="0..1000"):
        service.predict({**good, "distance_km": 1500.0}, pd.Timestamp("2026-04-01"))
    with pytest.raises(Rejected, match="must be numbers"):
        service.predict({**good, "distance_km": "soon"}, pd.Timestamp("2026-04-01"))


def test_dependency_timeout_gives_declared_fallback(result, cfg):
    release = threading.Event()
    service = ForecastService(result["chosen"], SlowStore(release), timeout_ms=20, cache_ttl_s=0.0)
    try:
        response = service.predict({"order_id": 7, "distance_km": 250.0, "warehouse_id": 1}, pd.Timestamp("2026-04-01"))
    finally:
        release.set()
    assert response["degraded"] and response["reason"] == "feature_timeout" and response["load_source"] == "fallback"
    assert np.isfinite(response["forecast_hours"]) and response["interval_hours"][0] < response["forecast_hours"]
    assert response["model_version"] == "ridge"


def test_out_of_contract_feature_is_replaced_by_missing(result):
    store = SlowStore(threading.Event(), value=(-1.0, 0.0))
    store.gate.set()
    service = ForecastService(result["chosen"], store, cache_ttl_s=0.0)
    response = service.predict({"order_id": 8, "distance_km": 250.0, "warehouse_id": 1}, pd.Timestamp("2026-04-01"))
    assert response["reason"] == "feature_out_of_contract" and response["degraded"]


def test_queue_limit_rejects_without_waiting(result):
    release = threading.Event()
    service = ForecastService(result["chosen"], SlowStore(release, value=(0.5, 1.0)), max_inflight=1, timeout_ms=5000)
    first = threading.Thread(
        target=lambda: service.predict({"order_id": 1, "distance_km": 10.0, "warehouse_id": 1}, None)
    )
    first.start()
    deadline = time.time() + 5
    while service.store.calls < 1 and time.time() < deadline:
        time.sleep(0.01)
    started = time.perf_counter()
    second = service.predict({"order_id": 2, "distance_km": 10.0, "warehouse_id": 1}, None)
    spent = time.perf_counter() - started
    release.set()
    first.join(timeout=5)
    assert service.store.calls == 1 and service.counters["rejected"] == 1
    assert second["reason"] == "queue_full" and second["degraded"] and spent < 1.0
    assert np.isfinite(second["forecast_hours"])


def test_cache_is_bounded_by_event_time_ttl(result, cfg):
    store = EventStore(result["load_events"], result["rain_events"], cfg["regions"])
    service = ForecastService(result["chosen"], store, cache_ttl_s=60.0, timeout_ms=5000)
    request = {"order_id": 3, "distance_km": 400.0, "warehouse_id": 2}
    base = pd.Timestamp("2026-04-03 12:00:00")
    first = service.predict(request, base)
    second = service.predict(request, base + pd.Timedelta(seconds=30))
    third = service.predict(request, base + pd.Timedelta(seconds=90))
    assert store.calls == 2
    assert first["forecast_hours"] == second["forecast_hours"] == third["forecast_hours"]
    assert first["load_source"] == "dependency" and second["load_source"] == "cached"


def test_http_contract(result):
    service = ForecastService(result["chosen"], SlowStore(threading.Event(), value=(0.5, 0.0)), cache_ttl_s=0.0)
    service.store.gate.set()
    client = TestClient(create_app(service))
    body = {"order_id": 5, "distance_km": 120.0, "warehouse_id": 4, "event_time": "2026-04-01T10:00:00"}
    ok = client.post("/v1/forecast", json=body)
    assert ok.status_code == 200 and ok.json()["features_version"] == "v1"
    missing = client.post("/v1/forecast", json={k: v for k, v in body.items() if k != "warehouse_id"})
    assert missing.status_code == 422
    unknown = client.post("/v1/forecast", json={**body, "warehouse_id": 999})
    assert unknown.status_code == 422 and unknown.json()["code"] == "unknown_warehouse"
    assert client.get("/health/ready").json()["features"] == train.FEATURES
