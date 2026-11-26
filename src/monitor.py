import numpy as np
import pandas as pd
from scipy import stats as sps

from src import evaluate
from src.replay import psi


def immediate(stream, cfg):
    rows = []
    for day, part in stream.groupby("day"):
        rows.append(
            {
                "day": int(day),
                "n": len(part),
                "error_rate": float(part.error.mean()),
                "p95_ms": float(np.percentile(part.latency_ms, 95)),
                "load_out_of_contract_share": float((part.load_raw < 0).mean()),
                "far_orders_share": float((part.distance_km >= cfg["eval"]["distance_bins"][-2]).mean()),
                "v2_share": float((part.served_version == "v2").mean()),
            }
        )
    return pd.DataFrame(rows)


def drift(reference, stream, cfg):
    rel = cfg["release"]
    rows = []
    streak = 0
    alert = None
    for _, part in stream.groupby("day"):
        cur = part.distance_km.to_numpy()
        value = psi(reference, cur)
        p_value = float(sps.ks_2samp(reference, cur).pvalue) if len(cur) else None
        candidate = bool(value >= rel["psi_threshold"] and p_value is not None and p_value < rel["ks_alpha"])
        streak = streak + 1 if candidate else 0
        if streak >= rel["drift_days"] and alert is None:
            alert = int(part.day.iloc[0])
        rows.append(
            {
                "day": int(part.day.iloc[0]),
                "n": len(cur),
                "mean_distance_km": float(cur.mean()),
                "psi": value,
                "ks_p_value": p_value,
                "candidate": candidate,
                "streak": streak,
            }
        )
    return pd.DataFrame(rows), alert


def quality(stream, as_of, close_hours):
    pred = stream.prediction.to_numpy()
    table = evaluate.cohort_table(stream, pred, as_of, close_hours)
    return table, evaluate.overall_mae(table, stream, pred)


def run(stream, reference_distance, cfg, transitions):
    rel = cfg["release"]
    table, alert_day = drift(reference_distance, stream, cfg)
    instant = immediate(stream, cfg)
    as_of = stream.event_time.max() + pd.Timedelta(hours=rel["monitor_as_of_hours"])
    cohorts, overall = quality(stream, as_of, cfg["cohort_close_hours"])
    broken = instant[instant.load_out_of_contract_share > 0]
    timeline = []
    if not broken.empty:
        first = broken.iloc[0]
        timeline.append(
            {
                "day": int(first.day),
                "signal": "data_quality:load_out_of_contract",
                "observations": int(round(first.load_out_of_contract_share * first.n)),
                "action": "признак заменён пропуском, проверен источник; падением качества не считается",
            }
        )
    if alert_day is not None:
        row = table[table.day == alert_day].iloc[0]
        timeline.append(
            {
                "day": alert_day,
                "signal": "drift:distance_km",
                "observations": int(row.n * rel["drift_days"]),
                "action": "подтвердить причину состава заказов; качество — только по зрелым когортам",
            }
        )
    for record in transitions:
        if record["to"] in ("rolled_back", "stable"):
            timeline.append(
                {
                    "day": int(record["day"]),
                    "signal": "release:" + record["reason"],
                    "observations": record["observations"],
                    "action": "переключить поток" if record["to"] == "rolled_back" else "закрыть инцидент",
                }
            )
    timeline.sort(key=lambda item: item["day"])
    broken_days = [int(d) for d in broken.day]
    return {
        "as_of": str(as_of),
        "immediate": instant,
        "drift": table,
        "drift_alert_day": alert_day,
        "cohorts": cohorts,
        "overall": overall,
        "data_quality_days": broken_days,
        "timeline": timeline,
    }
