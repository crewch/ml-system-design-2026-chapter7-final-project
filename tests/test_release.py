import numpy as np
import pandas as pd
import pytest

from src import pipeline, replay
from src.common import quick_config


def window(p95=5.0, errors=0, n=2000):
    return {"n": n, "errors": errors, "error_rate": errors / n, "p95_ms": p95}


REL = {"min_v2_requests": 1000, "error_limit": 0.01, "p95_limit_ms": 100.0, "canary_steps": [0.1, 0.5, 1.0]}


@pytest.fixture(scope="session")
def result():
    return pipeline.analyse(quick_config())


def test_user_share_is_stable_and_spread():
    shares = np.asarray([replay.user_share(u) for u in range(5000)])
    assert replay.user_share(42) == replay.user_share(42)
    assert shares.min() >= 0 and shares.max() < 1
    assert 0.08 < float((shares < 0.1).mean()) < 0.12


def test_release_path_and_automatic_rollback(result):
    transitions = result["transitions"]
    path = [(t["from"], t["to"], t["reason"]) for t in transitions]
    assert path == [
        ("shadow", "canary", "shadow_window_within_limits"),
        ("canary", "canary", "window_within_limits"),
        ("canary", "canary", "window_within_limits"),
        ("canary", "promoted", "reached_full_share"),
        ("promoted", "rolled_back", "two_windows:error_rate"),
        ("rolled_back", "stable", "recovery_confirmed"),
    ]
    rollback = next(t for t in transitions if t["to"] == "rolled_back")
    assert rollback["restored"] == result["v1"]["version"]
    assert rollback["versions"] == {"v1": result["v1"]["version"], "v2": result["chosen"]["version"]}
    assert rollback["limits"]["v2"]["errors"] > 0 and rollback["limits"]["v2"]["error_rate"] > 0.01
    assert rollback["share_after"] == 0.0 and rollback["observations"]["v2"] >= 1000
    windows = result["windows"]
    assert windows.state.tolist()[:2] == ["shadow", "shadow"]
    assert windows.share.tolist() == [0.0, 0.0, 0.1, 0.5, 1.0, 1.0, 1.0, 1.0, 0.0]
    assert windows.reason.tolist()[6:9] == ["violation:error_rate", "two_windows:error_rate", "recovery_confirmed"]
    assert windows.decision.tolist()[6:9] == ["keep", "rolled_back", "stable"]


def test_stream_follows_assignment_rules(result):
    stream, windows = result["stream"], result["windows"]
    rollback_day = int(windows[windows.decision == "rolled_back"].day.iloc[0])
    stable_day = int(windows[windows.decision == "stable"].day.iloc[0])
    assert stream.order_id.is_unique
    assert not ((stream.day > rollback_day) & (stream.assigned_version == "v2")).any()
    after = stream[stream.day == stable_day]
    assert after.served_version.eq("v1").all() and not after.error.any()
    shadow = stream[stream.state == "shadow"]
    assert shadow.served_version.eq("v1").all() and shadow.pred_v2.notna().all()
    assert (windows[windows.state == "shadow"].shadow_mean_abs_diff > 0).all()
    canary = stream[stream.state == "canary"]
    assert canary.groupby(["day", "user_id"]).assigned_version.nunique().max() == 1
    assert canary.assigned_version.eq("v2").any()
    steps = {row.day: row.share for row in windows[windows.state == "canary"].itertuples()}
    seen = {}
    for day in sorted(steps):
        part = canary[canary.day == day]
        expected = part.user_share < steps[day]
        assert part.assigned_version.eq("v2").equals(expected)
        for user, version in zip(part.user_id, expected, strict=True):
            assert not (seen.get(user) is True and not version)
            seen[user] = bool(version)
    errors = stream[stream.error]
    assert errors.assigned_version.eq("v2").all() and not errors.empty
    assert np.abs(errors.prediction - errors.pred_v1).max() < 1e-9
    assert stream.served_version.equals(stream.assigned_version)


def test_rules_hold_rollback_and_insufficient_data_apart():
    promoted = {"name": "promoted"}
    slow = window(p95=150.0)
    assert replay.next_step(promoted, 0, slow, REL) == (promoted, 1, "violation:p95_ms")
    state, streak, reason = replay.next_step(promoted, 1, slow, REL)
    assert (state, streak, reason) == ({"name": "rolled_back"}, 0, "two_windows:p95_ms")
    assert replay.next_step(promoted, 1, window(p95=90.0), REL) == (promoted, 0, "window_within_limits")
    assert replay.next_step(promoted, 1, window(p95=150.0, n=50), REL) == (promoted, 1, "insufficient_data")
    noisy = window(errors=30)
    assert replay.next_step(promoted, 0, noisy, REL)[2] == "violation:error_rate"
    assert replay.next_step(promoted, 1, noisy, REL)[2] == "two_windows:error_rate"


def test_shadow_and_canary_steps():
    shadow = {"name": "shadow"}
    assert replay.next_step(shadow, 0, window(), REL, 1) == (shadow, 0, "shadow_observation")
    first = replay.next_step(shadow, 0, window(), REL, 0)
    assert first == ({"name": "canary", "index": 0}, 0, "shadow_window_within_limits")
    second = replay.next_step(first[0], 0, window(), REL)
    assert second[:2] == ({"name": "canary", "index": 1}, 0) and replay.share_of(second[0], REL) == 0.5
    last = replay.next_step({"name": "canary", "index": 2}, 0, window(), REL)
    assert last[:2] == ({"name": "promoted"}, 0) and replay.share_of(last[0], REL) == 1.0
    assert replay.share_of(shadow, REL) == 0.0
    assert replay.violated(window(errors=40), REL) == ["error_rate"]
    assert replay.violated(window(n=3), REL) == []


def test_window_stats_per_version():
    frame = pd.DataFrame(
        {
            "served_version": ["v1", "v2", "v2", "v1"],
            "error": [False, True, False, False],
            "latency_ms": [1.0, 5.0, 3.0, 2.0],
        }
    )
    stats = replay.window_stats(frame)
    assert stats["v2"]["n"] == 2 and stats["v2"]["error_rate"] == pytest.approx(0.5)
    assert stats["v1"]["p95_ms"] == pytest.approx(2.0) and stats["v1"]["errors"] == 0
