import numpy as np
import pandas as pd

from src.common import period_bounds

HIDDEN = ["noise", "load_true", "rain_true", "actual_hours", "label_ready_at"]


def generate(cfg):
    rng = np.random.default_rng(cfg["seed"])
    start = pd.Timestamp(cfg["start"])
    bounds = period_bounds(cfg)
    total_days = bounds["replay"][1]
    hours = total_days * 24
    n_wh = cfg["warehouses"]
    n_reg = cfg["regions"]
    load_true = np.clip(
        0.5 + np.cumsum(rng.normal(0, cfg["load"]["step_sd"], (hours, n_wh)), axis=0),
        0,
        1,
    )
    hour_start = start + pd.to_timedelta(np.arange(hours), unit="h")
    lag = np.minimum(
        rng.exponential(cfg["load"]["arrival_mean_min"], (hours, n_wh)),
        cfg["load"]["arrival_max_min"],
    )
    broken = rng.random((hours, n_wh)) < cfg["drift"]["contract_break_share"]
    broken &= np.arange(hours)[:, None] >= cfg["drift"]["contract_break_from_day"] * 24
    lag_td = pd.to_timedelta(lag.ravel() * 60, unit="s").to_numpy().reshape(lag.shape)
    load_events = pd.DataFrame(
        {
            "warehouse_id": np.tile(np.arange(n_wh), hours),
            "event_time": np.repeat(hour_start.to_numpy(), n_wh),
            "arrival_time": (hour_start.to_numpy()[:, None] + lag_td).ravel(),
            "load": np.where(broken, -1.0, load_true).ravel(),
        }
    ).sort_values("arrival_time", ignore_index=True)
    rain_true = rng.random((total_days, n_reg)) < cfg["rain_prob"]
    day_start = start + pd.to_timedelta(np.arange(total_days), unit="D")
    rain_lag = rng.uniform(0, cfg["rain_arrival_max_min"], (total_days, n_reg))
    rain_td = pd.to_timedelta(rain_lag.ravel() * 60, unit="s").to_numpy().reshape(rain_lag.shape)
    rain_events = pd.DataFrame(
        {
            "region": np.tile(np.arange(n_reg), total_days),
            "event_time": np.repeat(day_start.to_numpy(), n_reg),
            "arrival_time": (day_start.to_numpy()[:, None] + rain_td).ravel(),
            "rain": rain_true.ravel().astype(float),
        }
    ).sort_values("arrival_time", ignore_index=True)
    parts = []
    for day in range(total_days):
        replay = bounds["replay"][0] <= day < bounds["replay"][1]
        n = cfg["replay_orders_per_day"] if replay else cfg["orders_per_day"]
        warehouse = rng.integers(0, n_wh, n)
        low = cfg["drift"]["distance_min"] if day >= cfg["drift"]["distance_from_day"] else 0.0
        distance = rng.uniform(low, 1000.0, n)
        event_time = pd.Series(day_start[day] + pd.to_timedelta(rng.uniform(0, 86400, n), unit="s"))
        hour = ((event_time - start).dt.total_seconds() // 3600).to_numpy(dtype=int)
        region = warehouse % n_reg
        load = load_true[hour, warehouse]
        rain = rain_true[day, region]
        lab = cfg["label"]
        noise = rng.normal(0, lab["noise"], n)
        actual = lab["intercept"] + lab["distance"] * distance + lab["load"] * load + lab["rain"] * rain + noise
        actual = np.clip(actual, lab["min_hours"], lab["max_hours"])
        lo, hi = cfg["label"].get("report_lag_hours", [1.0, 6.0])
        parts.append(
            pd.DataFrame(
                {
                    "user_id": rng.integers(0, cfg["users"], n),
                    "warehouse_id": warehouse,
                    "event_time": event_time,
                    "distance_km": distance,
                    "noise": noise,
                    "load_true": load,
                    "rain_true": rain,
                    "actual_hours": actual,
                    "label_ready_at": event_time + pd.to_timedelta(actual + rng.uniform(lo, hi, n), unit="h"),
                }
            )
        )
    orders = pd.concat(parts, ignore_index=True).sort_values("event_time", ignore_index=True)
    orders.insert(0, "order_id", np.arange(1, len(orders) + 1))
    orders["day"] = ((orders.event_time - start).dt.total_seconds() // 86400).astype(int)
    return orders, load_events, rain_events


def assemble(orders, load_events, rain_events, as_of=None, regions=10):
    rows = orders[["order_id", "event_time", "warehouse_id"]].copy()
    rows["region"] = rows.warehouse_id % regions
    if as_of is not None:
        load_events = load_events[load_events.arrival_time <= as_of]
        rain_events = rain_events[rain_events.arrival_time <= as_of]
    loads = load_events[["warehouse_id", "arrival_time", "load"]].sort_values("arrival_time")
    rains = rain_events[["region", "arrival_time", "rain"]].sort_values("arrival_time")
    left = rows.sort_values("event_time")
    feat = pd.merge_asof(
        left,
        loads,
        left_on="event_time",
        right_on="arrival_time",
        by="warehouse_id",
        direction="backward",
    )
    feat = pd.merge_asof(
        feat.drop(columns=["arrival_time"]),
        rains,
        left_on="event_time",
        right_on="arrival_time",
        by="region",
        direction="backward",
    ).drop(columns=["arrival_time", "region"])
    feat["load_missing"] = feat["load"].isna()
    feat["rain_missing"] = feat["rain"].isna()
    feat["load_raw"] = feat["load"]
    feat["load"] = feat["load"].where(feat["load"] >= 0)
    return feat.set_index("order_id").sort_index()


def with_features(orders, features):
    return pd.concat(
        [
            orders.set_index("order_id"),
            features.drop(columns=["event_time", "warehouse_id"]),
        ],
        axis=1,
    )
