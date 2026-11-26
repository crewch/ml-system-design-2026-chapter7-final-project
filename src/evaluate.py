import numpy as np
import pandas as pd


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def underestimation(y, p):
    return float(np.mean(np.maximum(y - p, 0)))


def block_ids(df, block_hours):
    seconds = (df.event_time - df.event_time.iloc[0]).dt.total_seconds().to_numpy()
    return (seconds // (block_hours * 3600)).astype(int)


def bootstrap_diff(y, pa, pb, blocks, n_resamples=1000, seed=2026):
    ids, inverse = np.unique(blocks, return_inverse=True)
    n_blocks = len(ids)
    err_a = np.bincount(inverse, weights=np.abs(y - pa), minlength=n_blocks)
    err_b = np.bincount(inverse, weights=np.abs(y - pb), minlength=n_blocks)
    counts = np.bincount(inverse, minlength=n_blocks)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blocks, (n_resamples, n_blocks))
    diffs = (err_a[idx].sum(axis=1) - err_b[idx].sum(axis=1)) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "diff": mae(y, pa) - mae(y, pb),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "blocks": int(n_blocks),
        "resamples": int(n_resamples),
        "share_positive": float(np.mean(diffs > 0)),
    }


def slice_rows(df, y, p, bins):
    rows = []
    edges = df.distance_km.to_numpy()
    for lo, hi in zip(bins[:-1], bins[1:], strict=False):
        mask = (edges >= lo) & (edges < hi)
        rows.append((f"distance_km:[{lo:g},{hi:g})", mask))
    rows.append(("rain", df.rain.to_numpy() == 1))
    rows.append(("no_rain", df.rain.to_numpy() == 0))
    rows.append(("load_missing", df.load_missing.to_numpy()))
    rows.append(("load_present", ~df.load_missing.to_numpy()))
    out = []
    for name, mask in rows:
        mask = np.asarray(mask, dtype=bool)
        out.append(
            {
                "slice": name,
                "n": int(mask.sum()),
                "share": float(mask.mean()),
                "mae": mae(y[mask], p[mask]) if mask.any() else None,
                "underestimation": underestimation(y[mask], p[mask]) if mask.any() else None,
            }
        )
    return out


def interval_report(y, p, pi, limits):
    lo = np.clip(p + pi[0], limits[0], limits[1])
    hi = np.clip(p + pi[1], limits[0], limits[1])
    return {
        "coverage": float(np.mean((y >= lo) & (y <= hi))),
        "mean_width": float(np.mean(hi - lo)),
        "median_width": float(np.median(hi - lo)),
        "n": len(y),
    }


def score(df, p, pi=None, limits=None):
    y = df.actual_hours.to_numpy()
    out = {"n": len(y), "mae": mae(y, p), "underestimation": underestimation(y, p)}
    if pi is not None:
        out["interval_90"] = interval_report(y, p, pi, limits)
    return out


def mature(df, cutoff):
    return df[df.label_ready_at <= cutoff]


def cohort_table(df, pred, as_of, close_hours):
    rows = []
    for day, part in df.groupby(df.event_time.dt.normalize()):
        closes_at = day + pd.Timedelta(hours=close_hours)
        known = int((part.label_ready_at <= as_of).sum())
        ready = closes_at <= as_of
        values = part.actual_hours.to_numpy()
        guesses = pred[part.index.to_numpy()] if ready else None
        rows.append(
            {
                "cohort_day": str(day.date()),
                "orders": len(part),
                "known_labels": known,
                "label_share": known / len(part),
                "closes_at": str(closes_at),
                "status": "ready" if ready else "immature",
                "in_denominator": bool(ready),
                "mae": mae(values, guesses) if ready else None,
            }
        )
    return pd.DataFrame(rows)


def overall_mae(table, df, pred):
    ready = table[table.status == "ready"]
    if ready.empty:
        return {"n": 0, "mae": None, "cohorts": 0}
    days = set(pd.to_datetime(ready.cohort_day))
    mask = df.event_time.dt.normalize().isin(days).to_numpy()
    return {
        "n": int(mask.sum()),
        "mae": mae(df.actual_hours.to_numpy()[mask], pred[mask]),
        "cohorts": len(ready),
    }
