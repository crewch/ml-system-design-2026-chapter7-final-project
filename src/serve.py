import argparse

import joblib
import uvicorn

from src.common import DEFAULT_CONFIG, ROOT, load_config
from src.generate import generate
from src.service import EventStore, ForecastService, create_app


def build(artifact, config):
    bundle = joblib.load(artifact)
    cfg = load_config(config)
    _, load_events, rain_events = generate(cfg)
    service_cfg = cfg["service"]
    service = ForecastService(
        bundle,
        EventStore(load_events, rain_events, cfg["regions"]),
        service_cfg["p95_budget_ms"],
        service_cfg["max_inflight"],
        service_cfg["cache_ttl_s"],
        service_cfg["store_timeout_ms"],
    )
    return create_app(service)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", default=str(ROOT / "artifacts" / "forecast.joblib"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(build(args.artifact, args.config), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
