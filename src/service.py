import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src import train

CONTRACT = {
    "min_distance_km": 0.0,
    "max_distance_km": 1000.0,
    "load_range": [0.0, 1.0],
    "rain_range": [0.0, 1.0],
}
DEGRADED = ("feature_timeout", "queue_full", "feature_out_of_contract")


class Rejected(Exception):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code
        self.detail = detail


class EventStore:
    def __init__(self, load_events, rain_events, regions=10, latency_ms=0.0):
        self.latency_s = latency_ms / 1000
        self.regions = regions
        self.loads = {
            int(w): (g.arrival_time.to_numpy(), g.load.to_numpy()) for w, g in load_events.groupby("warehouse_id")
        }
        self.rains = {int(r): (g.arrival_time.to_numpy(), g.rain.to_numpy()) for r, g in rain_events.groupby("region")}
        self.calls = 0

    @staticmethod
    def _latest(table, key, as_of):
        arrivals, values = table[key]
        index = np.searchsorted(arrivals, np.datetime64(as_of), side="right") - 1
        return float(values[index]) if index >= 0 else float("nan")

    def snapshot(self, warehouse_id, as_of):
        if self.latency_s:
            time.sleep(self.latency_s)
        self.calls += 1
        load = self._latest(self.loads, int(warehouse_id), as_of)
        rain = self._latest(self.rains, int(warehouse_id) % self.regions, as_of)
        return load, rain


def _in_range(value, bounds):
    return bool(np.isfinite(value) and bounds[0] <= value <= bounds[1])


class ForecastService:
    def __init__(
        self,
        bundle,
        store,
        p95_budget_ms=100.0,
        max_inflight=64,
        cache_ttl_s=0.0,
        timeout_ms=5.0,
        workers=16,
    ):
        self.bundle = bundle
        self.store = store
        self.p95_budget_ms = p95_budget_ms
        self.timeout_s = timeout_ms / 1000
        self.cache_ttl_s = cache_ttl_s
        self.cache = {}
        self.lock = threading.Lock()
        self.slots = threading.Semaphore(max_inflight)
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.counters = {"requests": 0, "degraded": 0, "rejected": 0, "store_calls": 0}

    def _validate(self, request):
        missing = [key for key in ("order_id", "distance_km", "warehouse_id") if request.get(key) is None]
        if missing:
            raise Rejected("missing_field", "missing: " + ",".join(missing))
        try:
            distance = float(request["distance_km"])
            warehouse = int(request["warehouse_id"])
        except (TypeError, ValueError) as exc:
            raise Rejected("invalid_type", "distance_km and warehouse_id must be numbers") from exc
        if not _in_range(distance, [CONTRACT["min_distance_km"], CONTRACT["max_distance_km"]]):
            raise Rejected(
                "distance_out_of_range",
                f"distance_km must be within 0..1000, got {distance}",
            )
        if warehouse not in self.bundle["warehouses"]:
            raise Rejected(
                "unknown_warehouse",
                f"warehouse {warehouse} is not in the model contract",
            )
        return distance, warehouse

    def _fetch(self, warehouse, as_of):
        if self.cache_ttl_s > 0:
            with self.lock:
                hit = self.cache.get(warehouse)
            if hit and as_of - hit[0] <= pd.Timedelta(seconds=self.cache_ttl_s):
                return hit[1], hit[2], True
        future = self.pool.submit(self.store.snapshot, warehouse, as_of)
        load, rain = future.result(timeout=self.timeout_s)
        with self.lock:
            self.counters["store_calls"] += 1
            if self.cache_ttl_s > 0:
                self.cache[warehouse] = (pd.Timestamp(as_of), load, rain)
        return load, rain, False

    def _respond(self, request, distance, load, rain, reason, cached=False):
        version = self.bundle["version"]
        load_ok = _in_range(load, CONTRACT["load_range"])
        rain_ok = _in_range(rain, CONTRACT["rain_range"])
        if not (load_ok and rain_ok) and reason is None:
            reason = "feature_out_of_contract" if np.isfinite(load) and np.isfinite(rain) else None
        row = [
            distance,
            load if load_ok else float("nan"),
            float(not load_ok),
            rain if rain_ok else float("nan"),
            float(not rain_ok),
        ]
        values = train.manual_features(row, self.bundle)
        frame = pd.DataFrame([values], columns=self.bundle["features"])
        forecast = float(self.bundle["model"].predict(frame)[0])
        lo, hi = self.bundle["pi"]
        degraded = reason in DEGRADED
        with self.lock:
            self.counters["requests"] += 1
            self.counters["degraded"] += int(degraded)
            self.counters["rejected"] += int(reason == "queue_full")
        source = "fallback" if not load_ok else ("cached" if cached else "dependency")
        return {
            "order_id": request["order_id"],
            "forecast_hours": round(forecast, 3),
            "interval_hours": [
                round(max(forecast + lo, 1.0), 3),
                round(min(forecast + hi, 168.0), 3),
            ],
            "model_version": version["model"],
            "data_version": version["data"],
            "features_version": version["features"],
            "load_source": source,
            "degraded": degraded,
            "reason": reason,
        }

    def predict(self, request, as_of):
        distance, warehouse = self._validate(request)
        if not self.slots.acquire(blocking=False):
            return self._respond(request, distance, float("nan"), float("nan"), "queue_full")
        try:
            try:
                load, rain, cached = self._fetch(warehouse, as_of)
            except TimeoutError:
                return self._respond(request, distance, float("nan"), float("nan"), "feature_timeout")
        finally:
            self.slots.release()
        return self._respond(request, distance, load, rain, None, cached)


class ForecastRequest(BaseModel):
    order_id: int
    distance_km: float = Field(ge=0, le=1000)
    warehouse_id: int
    event_time: datetime


def create_app(service):
    app = FastAPI(title="delivery-forecast")
    app.state.service = service

    @app.exception_handler(Rejected)
    async def rejected(_: Request, exc: Rejected):
        return JSONResponse(status_code=422, content={"code": exc.code, "detail": exc.detail})

    @app.post("/v1/forecast")
    def forecast(body: ForecastRequest):
        return service.predict(body.model_dump(), pd.Timestamp(body.event_time))

    @app.get("/health/ready")
    def ready():
        version = service.bundle["version"]
        return {"status": "ok", **version, "features": service.bundle["features"]}

    @app.get("/metrics")
    def metrics():
        return dict(service.counters)

    return app
