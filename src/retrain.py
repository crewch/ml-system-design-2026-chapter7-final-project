import time

import numpy as np
import pandas as pd

from src import train


def _latency_p95(bundle, rows, n=300):
    frame = rows[bundle["features"]].astype(float).to_numpy()
    samples = []
    for index in range(n):
        row = frame[index % len(frame)]
        t0 = time.perf_counter_ns()
        bundle["model"].predict(pd.DataFrame([row], columns=bundle["features"]))
        samples.append((time.perf_counter_ns() - t0) / 1e6)
    return float(np.percentile(samples, 95))


def parity_gap(bundle, rows):
    values = train.predict(bundle["model"], rows)
    manual = [
        float(bundle["model"].named_steps["model"].predict(train.manual_features(row, bundle)[None, :])[0])
        for row in rows[bundle["features"]].astype(float).to_numpy()
    ]
    return float(np.abs(values - np.asarray(manual)).max())


def gate(candidate, incumbent_mae, gate_df, cfg, features):
    reasons = []
    mae_value = float(np.mean(np.abs(gate_df.actual_hours.to_numpy() - train.predict(candidate["model"], gate_df))))
    if mae_value > incumbent_mae + cfg["retrain"]["tolerance_mae"]:
        reasons.append("quality_worse_than_incumbent")
    if list(candidate["features"]) != list(features):
        reasons.append("feature_set_changed")
    gap = parity_gap(candidate, gate_df.iloc[:200])
    if gap > 1e-9:
        reasons.append("parity_broken")
    p95 = _latency_p95(candidate, gate_df.iloc[:300])
    if p95 > cfg["retrain"]["gate_p95_ms"]:
        reasons.append("model_call_p95_over_budget")
    return {
        "accepted": not reasons,
        "reasons": reasons,
        "mae": mae_value,
        "incumbent_mae": float(incumbent_mae),
        "parity_max_abs_diff": gap,
        "model_call_p95_ms": p95,
    }


def run(history, gate_df, incumbent, cfg, features=train.FEATURES):
    cal = history[history.day >= cfg["period_days"]["train"]]
    incumbent_mae = float(np.mean(np.abs(gate_df.actual_hours.to_numpy() - train.predict(incumbent["model"], gate_df))))
    version = {
        "data": f"retrain-days-{int(history.day.min())}-{int(history.day.max())}",
        "features": incumbent["version"]["features"],
    }
    candidates = {
        "ridge_full_history": train.build_bundle("ridge", history, cal, cfg, {**version, "model": "ridge"}),
        "median_weak": train.build_bundle("median", history, cal, cfg, {**version, "model": "median"}),
    }
    results = {}
    chosen = None
    for name, bundle in candidates.items():
        result = gate(bundle, incumbent_mae, gate_df, cfg, features)
        result["version"] = bundle["version"]
        results[name] = result
        if result["accepted"] and chosen is None:
            chosen = (name, bundle)
    return {
        "gate": {
            "n": len(gate_df),
            "days": sorted(int(d) for d in gate_df.day.unique()),
            "as_of": str(gate_df.label_ready_at.max()),
        },
        "incumbent_mae": incumbent_mae,
        "candidates": results,
        "decision": {"accepted": chosen[0], "version": chosen[1]["version"]}
        if chosen
        else {"accepted": None, "version": incumbent["version"]},
    }, chosen
