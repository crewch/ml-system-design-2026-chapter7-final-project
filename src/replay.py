import hashlib

import numpy as np
import pandas as pd

from src import train


def psi(ref, cur, bins=10):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts = np.histogram(ref, edges)[0] + 0.5
    cur_counts = np.histogram(cur, edges)[0] + 0.5
    share = cur_counts / cur_counts.sum()
    base = ref_counts / ref_counts.sum()
    return float(np.sum((share - base) * np.log(share / base)))


def user_share(user_id):
    digest = hashlib.sha256(f"user-{int(user_id)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def window_stats(frame):
    out = {}
    for version, part in frame.groupby("served_version"):
        out[version] = {
            "n": len(part),
            "errors": int(part.error.sum()),
            "error_rate": float(part.error.mean()),
            "p95_ms": nearest_rank(part.latency_ms.to_numpy()) if len(part) else None,
        }
    return out


def nearest_rank(values):
    ordered = np.sort(values)
    return float(ordered[max(int(np.ceil(0.95 * len(ordered))) - 1, 0)])


def violated(stats, cfg):
    found = []
    if stats["error_rate"] > cfg["error_limit"]:
        found.append("error_rate")
    if stats["p95_ms"] is not None and stats["p95_ms"] > cfg["p95_limit_ms"]:
        found.append("p95_ms")
    return found


def next_step(state, streak, v2_stats, cfg, shadow_left=0):
    if v2_stats["n"] < cfg["min_v2_requests"]:
        return state, streak, "insufficient_data"
    bad = violated(v2_stats, cfg)
    if bad:
        streak += 1
        if streak >= 2:
            return {"name": "rolled_back"}, 0, "two_windows:" + ",".join(bad)
        return state, streak, "violation:" + ",".join(bad)
    if state["name"] == "shadow":
        if shadow_left > 0:
            return state, 0, "shadow_observation"
        return {"name": "canary", "index": 0}, 0, "shadow_window_within_limits"
    if state["name"] == "canary":
        if state["index"] + 1 < len(cfg["canary_steps"]):
            return (
                {"name": "canary", "index": state["index"] + 1},
                0,
                "window_within_limits",
            )
        return {"name": "promoted"}, 0, "reached_full_share"
    return state, 0, "window_within_limits"


def share_of(state, cfg):
    if state["name"] == "canary":
        return cfg["canary_steps"][state["index"]]
    return 1.0 if state["name"] == "promoted" else 0.0


def simulate(replay_df, v1, v2, cfg, seed=2026):
    rng = np.random.default_rng(seed)
    rel = cfg["release"]
    rel.setdefault("p95_limit_ms", cfg["service"]["p95_budget_ms"])
    frame = replay_df.reset_index()
    version_of = {"v1": v1["version"], "v2": v2["version"]}
    pred1 = train.predict(v1["model"], frame)
    pred2 = train.predict(v2["model"], frame)
    out = pd.DataFrame(
        {
            "order_id": frame.order_id.to_numpy(),
            "user_id": frame.user_id.to_numpy(),
            "day": frame.day.to_numpy(),
            "event_time": frame.event_time.to_numpy(),
            "actual_hours": frame.actual_hours.to_numpy(),
            "label_ready_at": frame.label_ready_at.to_numpy(),
            "distance_km": frame.distance_km.to_numpy(),
            "load_raw": frame.load_raw.to_numpy(),
            "pred_v1": pred1,
            "pred_v2": pred2,
        }
    )
    out["user_share"] = [user_share(u) for u in frame.user_id.to_numpy()]
    base = rng.lognormal(np.log(rel["latency_median_ms"]), rel["latency_sigma"], len(out))
    out["latency_base_ms"] = base
    state = {"name": "shadow"}
    streak = 0
    transitions = []
    windows = []
    first_day = int(out.day.min())
    for day, part in out.groupby("day", sort=True):
        share = share_of(state, rel)
        candidate = state["name"] in ("canary", "promoted")
        assigned = np.where(candidate & (part.user_share.to_numpy() < share), "v2", "v1")
        fault = day in rel["fault_days"]
        error = (assigned == "v2") & fault & (rng.random(len(part)) < rel["fault_error_rate"])
        served = assigned
        latency = part.latency_base_ms.to_numpy() + np.where(error, 5.0, 0.0)
        pred = np.where((served == "v1") | error, part.pred_v1.to_numpy(), part.pred_v2.to_numpy())
        out.loc[part.index, "assigned_version"] = assigned
        out.loc[part.index, "served_version"] = served
        out.loc[part.index, "error"] = error
        out.loc[part.index, "latency_ms"] = latency
        out.loc[part.index, "prediction"] = pred
        out.loc[part.index, "state"] = state["name"]
        if state["name"] == "shadow":
            shadow_diff = float(np.abs(part.pred_v1.to_numpy() - part.pred_v2.to_numpy()).mean())
        else:
            shadow_diff = None
        served_part = out.loc[part.index]
        stats = window_stats(served_part)
        for name in ("v1", "v2"):
            stats.setdefault(name, {"n": 0, "errors": 0, "error_rate": 0.0, "p95_ms": None})
        if state["name"] == "shadow":
            shadow_p95 = float(np.percentile(part.latency_base_ms, 95))
            stats["v2"] = {"n": int(len(part)), "errors": 0, "error_rate": 0.0, "p95_ms": shadow_p95}
        if state["name"] == "rolled_back":
            bad = violated(stats["v1"], rel)
            new_state = {"name": "stable"} if not bad and stats["v1"]["n"] >= rel["min_window_requests"] else state
            streak = 0
            reason = "recovery_confirmed" if new_state != state else "recovery_unconfirmed:" + ",".join(bad)
        elif state["name"] == "stable":
            new_state, streak, reason = state, 0, "stable"
        else:
            new_state, streak, reason = next_step(
                state, streak, stats["v2"], rel, cfg["release"]["shadow_days"] - 1 - int(day - first_day)
            )
        row = {
            "window": int(day - first_day),
            "day": int(day),
            "state": state["name"],
            "share": share,
            "shadow_mean_abs_diff": shadow_diff,
            "decision": new_state["name"] if new_state != state else "keep",
            "reason": reason,
            **{f"n_{k}": v["n"] for k, v in stats.items()},
            **{f"errors_{k}": v["errors"] for k, v in stats.items()},
            "p95_v1_ms": stats["v1"]["p95_ms"],
            "p95_v2_ms": stats["v2"]["p95_ms"],
        }
        windows.append(row)
        if new_state != state:
            transitions.append(
                {
                    "t": str(part.event_time.max()),
                    "window": int(day - first_day),
                    "from": state["name"],
                    "to": new_state["name"],
                    "reason": reason,
                    "day": int(day),
                    "share_before": share,
                    "share_after": share_of(new_state, rel),
                    "observations": {k: v["n"] for k, v in stats.items()},
                    "limits": stats,
                    "versions": {"v1": version_of["v1"], "v2": version_of["v2"]},
                    "restored": version_of["v1"] if new_state["name"] == "rolled_back" else None,
                }
            )
        state = new_state
    out["assigned_version"] = out.assigned_version.astype(str)
    out["served_version"] = out.served_version.astype(str)
    return out, transitions, pd.DataFrame(windows)
