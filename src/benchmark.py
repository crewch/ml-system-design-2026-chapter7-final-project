import io
import threading
import time
import tracemalloc

import joblib
import numpy as np
import pandas as pd


def summarize(values):
    array = np.asarray(values, dtype=float)
    if not len(array):
        return {"n": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None}
    ordered = np.sort(array)

    def rank(q):
        return float(ordered[max(int(np.ceil(q * len(ordered))) - 1, 0)])

    return {
        "n": len(array),
        "p50_ms": rank(0.5),
        "p95_ms": rank(0.95),
        "p99_ms": rank(0.99),
        "mean_ms": float(array.mean()),
    }


def model_calls(bundle, rows, repeats=2000, seed=2026):
    rng = np.random.default_rng(seed)
    features = bundle["features"]
    frame = rows[features].astype(float).to_numpy()
    model = bundle["model"]
    for _ in range(200):
        model.predict(pd.DataFrame(frame[rng.integers(0, len(frame), 8)], columns=features))
    single, batch32 = [], []
    for _ in range(repeats):
        row = frame[rng.integers(0, len(frame))]
        t0 = time.perf_counter_ns()
        model.predict(pd.DataFrame([row], columns=features))
        single.append((time.perf_counter_ns() - t0) / 1e6)
    for _ in range(repeats // 10):
        block = frame[rng.integers(0, len(frame), 32)]
        t0 = time.perf_counter_ns()
        model.predict(pd.DataFrame(block, columns=features))
        batch32.append((time.perf_counter_ns() - t0) / 1e6 / 32)
    return {"single": summarize(single), "batch32_per_row": summarize(batch32)}


def bundle_bytes(bundle):
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    return buffer.getvalue()


def bundle_memory(blob):
    tracemalloc.start()
    tracemalloc.reset_peak()
    joblib.load(io.BytesIO(blob))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def load_profile(make_request, rps, duration_s, threads, deadline=None):
    stop = threading.Event()
    latencies = []
    degraded = 0
    lock = threading.Lock()

    def worker(index):
        nonlocal degraded
        start = time.perf_counter()
        i = 0
        while not stop.is_set():
            target = start + (i * threads + index) / rps
            pause = target - time.perf_counter()
            if pause > 0:
                time.sleep(pause)
            t0 = time.perf_counter()
            response = make_request()
            spent = (time.perf_counter() - t0) * 1000
            with lock:
                latencies.append(spent)
                degraded += int(response["degraded"])
            i += 1
            if time.perf_counter() - start >= duration_s:
                return

    started = time.perf_counter()
    pool = [threading.Thread(target=worker, args=(k,)) for k in range(threads)]
    for item in pool:
        item.start()
    for item in pool:
        item.join()
    elapsed = time.perf_counter() - started
    stats = summarize(latencies)
    stats["target_rps"] = rps
    stats["achieved_rps"] = len(latencies) / elapsed
    stats["degraded_share"] = degraded / len(latencies) if latencies else None
    stats["latencies_ms"] = latencies
    return stats


def compare(before, after, rps_list, duration_s, warmup_s, repeats, threads, seed=2026):
    out = []
    for rps in rps_list:
        for repeat in range(repeats):
            for mode, factory in (("before", before), ("after", after)):
                service, make_request = factory()
                load_profile(make_request, rps, warmup_s, threads)
                stats = load_profile(make_request, rps, duration_s, threads)
                out.append(
                    {
                        "rps": rps,
                        "repeat": repeat,
                        "mode": mode,
                        **stats,
                        "store_calls": service.counters["store_calls"],
                    }
                )
    return out
