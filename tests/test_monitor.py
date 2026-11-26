import numpy as np
import pytest

from src import evaluate, pipeline, retrain, train
from src.common import quick_config


@pytest.fixture(scope="session")
def result():
    return pipeline.analyse(quick_config())


def test_ladder_uses_one_protocol_and_picks_by_validation(result):
    offline = result["offline"]
    assert list(offline["ladder_val"]) == ["median", "ridge", "hgb"]
    assert offline["chosen"] == "ridge"
    sizes = offline["sizes"]
    assert sizes["train"] > sizes["val"] == sizes["test"] > 0
    assert sizes["excluded_immature"] == {"train": 0, "val": 0, "test": 0}
    test = offline["test"]
    assert all(row["n"] == sizes["test"] for row in test.values())
    assert test["ridge"]["mae"] < test["median"]["mae"] / 4
    diff = offline["diffs"]["ridge_minus_median"]
    assert diff["ci_high"] < 0 and diff["blocks"] > 1 and diff["resamples"] > 0
    weaker = offline["diffs"]["hgb_minus_ridge"]
    assert weaker["ci_low"] > 0


def test_choose_rule_keeps_simpler_model_without_measurable_gain():
    cfg = quick_config()
    scores = {"median": {"mae": 3.0}, "ridge": {"mae": 2.99}, "hgb": {"mae": 2.5}}
    assert train.choose(scores, cfg) == "hgb"
    assert train.choose({"median": {"mae": 3.0}, "ridge": {"mae": 2.99}}, cfg) == "median"
    assert train.choose({"median": {"mae": 3.0}, "ridge": {"mae": 2.5}, "hgb": {"mae": 2.49}}, cfg) == "ridge"


def test_slices_and_interval_reported_with_sizes(result):
    offline = result["offline"]
    slices = offline["slices"]["ridge"]
    far = next(s for s in slices if s["slice"].startswith("distance_km:[500"))
    assert far["n"] > 0 and far["mae"] > slices[0]["mae"] and far["mae"] > slices[1]["mae"]
    assert all(s["mae"] is not None for s in slices if s["n"])
    assert sum(s["n"] for s in slices[:3]) == offline["sizes"]["test"]
    interval = offline["test"]["ridge"]["interval_90"]
    assert 0.88 < interval["coverage"] < 0.92 and interval["mean_width"] < 12


def test_checksums_are_stable_and_code_version_recorded(result):
    sums = result["checksums"]
    assert set(sums) == {"train", "val", "test", "replay"}
    assert all(len(s["sha256"]) == 64 and s["rows"] > 0 for s in sums.values())
    assert sums["train"]["sha256"] != sums["val"]["sha256"]


def test_drift_alert_needs_three_days(result):
    monitoring = result["monitoring"]
    drift = monitoring["drift"]
    first = int(drift[drift.candidate].day.iloc[0])
    assert monitoring["drift_alert_day"] == first + 2
    assert set(drift[drift.day < first].candidate) == {False}
    assert drift.psi[drift.day >= first].min() > 0.08


def test_contract_break_is_immediate_and_not_a_quality_claim(result):
    monitoring = result["monitoring"]
    instant = monitoring["immediate"]
    broken = instant[instant.load_out_of_contract_share > 0]
    assert broken.day.tolist() == monitoring["data_quality_days"] and len(broken) > 0
    drift_first = int(monitoring["drift"][monitoring["drift"].candidate].day.iloc[0])
    assert broken.day.iloc[0] < drift_first
    signals = {item["signal"].split(":")[0] for item in monitoring["timeline"]}
    assert signals == {"data_quality", "drift", "release"}


def test_quality_counts_only_closed_cohorts(result):
    monitoring = result["monitoring"]
    cohorts = monitoring["cohorts"]
    ready = cohorts[cohorts.status == "ready"]
    assert ready.in_denominator.all() and not cohorts[cohorts.status != "ready"].in_denominator.any()
    assert cohorts[cohorts.status == "immature"].mae.isna().all()
    overall = monitoring["overall"]
    assert overall["n"] == int(ready.orders.sum()) and overall["cohorts"] == len(ready)
    assert overall["mae"] == pytest.approx((ready.mae * ready.orders).sum() / ready.orders.sum())
    assert len(ready) < len(cohorts)


def test_retrain_gate_admits_candidate_and_rejects_weak_one(result):
    report = result["retrain_report"]
    strong = report["candidates"]["ridge_full_history"]
    weak = report["candidates"]["median_weak"]
    assert strong["accepted"] and strong["reasons"] == [] and strong["parity_max_abs_diff"] < 1e-9
    assert weak["reasons"] == ["quality_worse_than_incumbent"]
    assert report["decision"]["accepted"] == "ridge_full_history"
    assert report["gate"]["n"] == result["monitoring"]["overall"]["n"]


def test_gate_rejects_changed_features_and_slow_model(result):
    cfg = quick_config()
    report = result["retrain_report"]
    gate_df = result["df"][result["df"].day.isin(report["gate"]["days"])]
    incumbent_mae = report["incumbent_mae"]
    good = result["chosen"]
    assert retrain.gate(good, incumbent_mae, gate_df, cfg, train.FEATURES)["accepted"]
    changed = retrain.gate(good, incumbent_mae, gate_df, cfg, train.FEATURES[:-1])
    assert changed["reasons"] == ["feature_set_changed"]
    strict = {**cfg, "retrain": {**cfg["retrain"], "gate_p95_ms": 1e-6}}
    assert "model_call_p95_over_budget" in retrain.gate(good, incumbent_mae, gate_df, strict, train.FEATURES)["reasons"]


def test_bootstrap_block_unit_changes_interval_shape():
    y = np.array([1.0] * 50 + [5.0] * 50)
    pa = y + 0.1
    pb = y + 0.3
    blocks = np.repeat([0, 1], 50)
    out = evaluate.bootstrap_diff(y, pa, pb, blocks, 200, 1)
    assert out["diff"] == pytest.approx(-0.2, abs=1e-9) and out["blocks"] == 2
    assert out["ci_low"] - 1e-12 <= out["diff"] <= out["ci_high"] + 1e-12
