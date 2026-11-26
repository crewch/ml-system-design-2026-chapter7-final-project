import pandas as pd

from src import train


def build_dataset(cfg):
    from src.generate import assemble, generate, with_features

    orders, load_events, rain_events = generate(cfg)
    features = assemble(orders, load_events, rain_events, regions=cfg["regions"])
    return with_features(orders, features), orders, load_events, rain_events


def cutoff_for_day(day, cfg):
    return pd.Timestamp(cfg["start"]) + pd.Timedelta(days=day) + pd.Timedelta(hours=cfg["cohort_close_hours"])


def split_period(df, days, cfg):
    part = df[df.day.isin(days)]
    cutoff = cutoff_for_day(max(days) + 1, cfg)
    mature = part.label_ready_at <= cutoff
    return part[mature], part[~mature]


def run(cfg, df):
    from src import evaluate

    bounds_days = {}
    start_day = 0
    for name, days in cfg["period_days"].items():
        bounds_days[name] = list(range(start_day, start_day + days))
        start_day += days
    train_df, train_excluded = split_period(df, bounds_days["train"], cfg)
    val_all, val_excluded = split_period(df, bounds_days["val"], cfg)
    test_df, test_excluded = split_period(df, bounds_days["test"], cfg)
    cal_days = bounds_days["val"][: cfg["eval"]["calibration_days"]]
    cal_df = val_all[val_all.day.isin(cal_days)]
    check_df = val_all[~val_all.day.isin(cal_days)]
    pipes = {name: train.fit(name, train_df, cfg) for name in train.LADDER + ["hgb_small"]}
    version = {
        "data": f"days-{bounds_days['train'][0]}-{bounds_days['train'][-1]}",
        "model": None,
        "features": "v1",
    }
    bundles = {
        name: train.build_bundle(name, train_df, cal_df, cfg, {**version, "model": name})
        for name in train.LADDER + ["hgb_small"]
    }
    limits = [cfg["label"]["min_hours"], cfg["label"]["max_hours"]]
    ladder = {name: evaluate.score(val_all, train.predict(pipe, val_all)) for name, pipe in pipes.items()}
    chosen = train.choose(ladder, cfg)
    test_scores = {
        name: evaluate.score(test_df, train.predict(pipe, test_df), bundles[name]["pi"], limits)
        for name, pipe in pipes.items()
    }
    val_intervals = {
        name: evaluate.interval_report(
            check_df.actual_hours.to_numpy(),
            train.predict(pipe, check_df),
            bundles[name]["pi"],
            limits,
        )
        for name, pipe in pipes.items()
    }
    blocks = evaluate.block_ids(test_df, cfg["eval"]["block_hours"])
    preds = {name: train.predict(pipe, test_df) for name, pipe in pipes.items()}
    y = test_df.actual_hours.to_numpy()
    diffs = {
        f"{a}_minus_{b}": evaluate.bootstrap_diff(y, preds[a], preds[b], blocks, cfg["eval"]["bootstrap"], cfg["seed"])
        for a, b in (("ridge", "median"), ("hgb", "ridge"), (chosen, "median"))
    }
    slices = {name: evaluate.slice_rows(test_df, y, preds[name], cfg["eval"]["distance_bins"]) for name in train.LADDER}
    result = {
        "bounds": {
            name: {
                "days": days,
                "first": str(df[df.day == days[0]].event_time.min()),
                "last": str(df[df.day == days[-1]].event_time.max()),
                "cutoff": str(cutoff_for_day(days[-1] + 1, cfg)),
            }
            for name, days in bounds_days.items()
        },
        "sizes": {
            "train": len(train_df),
            "val": len(val_all),
            "test": len(test_df),
            "excluded_immature": {
                "train": len(train_excluded),
                "val": len(val_excluded),
                "test": len(test_excluded),
            },
            "calibration": len(cal_df),
            "calibration_check": len(check_df),
        },
        "ladder_val": {name: ladder[name] for name in train.LADDER},
        "step_fixes": {name: train.STEP_FIXES[name] for name in train.LADDER},
        "chosen": chosen,
        "test": {name: test_scores[name] for name in train.LADDER + ["hgb_small"]},
        "interval_check_val": {name: val_intervals[name] for name in train.LADDER},
        "diffs": diffs,
        "slices": slices,
        "rain_share_test": float(test_df.rain.mean()),
        "load_missing_share_test": float(test_df.load_missing.mean()),
    }
    return result, pipes, bundles, (train_df, val_all, test_df)
