import argparse
import json

import joblib
import numpy as np
import pandas as pd

from src import benchmark, evaluate_run, monitor, replay, retrain, train
from src.common import (
    ROOT,
    code_version,
    load_config,
    period_bounds,
    quick_config,
    sha256_text,
    versions,
    write_json,
    write_text,
)
from src.service import EventStore, ForecastService


def markdown(table, floatfmt="{:.3f}"):
    headers = list(table.columns)
    lines = ["| " + " | ".join(map(str, headers)) + " |", "|" + "---|" * len(headers)]
    for row in table.itertuples(index=False):
        cells = []
        for value in row:
            if isinstance(value, (float, np.floating)) and np.isfinite(value):
                cells.append(floatfmt.format(value))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load_table(load):
    summary = (
        pd.DataFrame(load)
        .groupby(["rps", "mode"])
        .agg(
            p50=("p50_ms", "median"),
            p95=("p95_ms", "median"),
            p99=("p99_ms", "median"),
            achieved=("achieved_rps", "median"),
            degraded=("degraded_share", "median"),
            store_calls=("store_calls", "median"),
        )
        .reset_index()
    )
    return summary.rename(columns={"rps": "целевой rps", "mode": "режим", "achieved": "достигнуто rps"})


def render_tables(
    offline,
    load,
    release_windows,
    monitoring,
    retrain_report,
    model_timing,
    cache,
    chosen,
):
    parts = [
        "# Таблицы результатов",
        "",
        "Все таблицы создаются кодом `python -m src.pipeline`.",
        "",
    ]
    parts += ["## Лестница моделей (валидация и тест)", ""]
    rows = []
    for name in train.LADDER:
        val, test = offline["ladder_val"][name], offline["test"][name]
        rows.append(
            {
                "модель": name,
                "MAE val": val["mae"],
                "MAE test": test["mae"],
                "недооценка test": test["underestimation"],
                "n test": test["n"],
                "что устраняет": offline["step_fixes"][name],
            }
        )
    parts += [
        markdown(pd.DataFrame(rows)),
        "",
        "Выбранная модель: **"
        + chosen
        + "** (правило: переход на следующую ступень, если MAE на валидации лучше минимум на 0,02 ч).",
        "",
    ]
    parts += [
        "## Доверительные интервалы разности MAE на тесте (бутстрэп по блокам 6 ч)",
        "",
    ]
    parts += [
        markdown(
            pd.DataFrame(
                [
                    {
                        "сравнение": k,
                        "разность": v["diff"],
                        "низ 95%": v["ci_low"],
                        "верх 95%": v["ci_high"],
                        "блоки": v["blocks"],
                    }
                    for k, v in offline["diffs"].items()
                ]
            )
        ),
        "",
    ]
    parts += ["## Срезы теста, выбранная модель", ""]
    parts += [markdown(pd.DataFrame(offline["slices"][chosen])), ""]
    parts += ["## 90% прогнозный интервал", ""]
    rows = [
        {"набор": "val (проверка калибровки)", **offline["interval_check_val"][chosen]},
        {"набор": "test", **offline["test"][chosen]["interval_90"]},
    ]
    parts += [markdown(pd.DataFrame(rows)), ""]
    parts += ["## Вызов модели (без сервиса)", ""]
    rows = [
        {"режим": "один заказ", **model_timing["single"]},
        {"режим": "пакет 32, на заказ", **model_timing["batch32_per_row"]},
    ]
    parts += [
        markdown(pd.DataFrame(rows)),
        "",
        f"Размер артефакта: {cache['artifact_bytes']} байт; "
        f"память при загрузке (пик tracemalloc): {cache['artifact_memory_bytes']} байт.",
        "",
    ]
    parts += ["## Нагрузка: до и после кеширования признака", ""]
    if not load:
        parts += ["Нагрузка не запускалась (`--skip-load`).", ""]
    else:
        parts += [markdown(load_table(load), "{:.2f}"), ""]
    parts += ["## Окна выпуска (тень → канарейка → откат)", ""]
    parts += [markdown(release_windows, "{:.2f}"), ""]
    parts += ["## Немедленные сигналы по дням воспроизведения", ""]
    parts += [
        markdown(
            monitoring["immediate"].rename(
                columns={
                    "day": "день",
                    "n": "заказов",
                    "error_rate": "доля ошибок",
                    "p95_ms": "p95 мс",
                    "load_out_of_contract_share": "load вне контракта",
                    "far_orders_share": "доля дальних",
                    "v2_share": "доля v2",
                }
            ),
            "{:.4f}",
        ),
        "",
    ]
    parts += ["## Сдвиг расстояния", ""]
    parts += [
        markdown(
            monitoring["drift"].rename(
                columns={
                    "day": "день",
                    "mean_distance_km": "среднее расстояние",
                    "psi": "PSI",
                    "ks_p_value": "p KS",
                    "candidate": "кандидат",
                    "streak": "серия",
                }
            ),
            "{:.4f}",
        ),
        "",
    ]
    parts += ["## Когорты качества", ""]
    parts += [
        markdown(
            monitoring["cohorts"]
            .drop(columns=["closes_at"])
            .rename(
                columns={
                    "cohort_day": "день",
                    "orders": "заказов",
                    "known_labels": "меток",
                    "label_share": "доля меток",
                    "status": "статус",
                    "in_denominator": "в знаменателе",
                    "mae": "MAE",
                }
            ),
            "{:.4f}",
        ),
        "",
    ]
    parts += ["## Кандидаты переобучения", ""]
    parts += [
        markdown(
            pd.DataFrame(
                [
                    {
                        "кандидат": k,
                        "допуск": v["accepted"],
                        "MAE": v["mae"],
                        "p95 вызова мс": v["model_call_p95_ms"],
                        "причины": v["reasons"],
                    }
                    for k, v in retrain_report["candidates"].items()
                ]
            )
        ),
        "",
    ]
    return "\n".join(parts)


def analyse(cfg):
    df, orders, load_events, rain_events = evaluate_run.build_dataset(cfg)
    bounds = period_bounds(cfg)
    checksums = {
        name: {
            "rows": int((df.day >= a).sum() if name == "replay" else ((df.day >= a) & (df.day < b)).sum()),
            "sha256": sha256_text(df[(df.day >= a) & (df.day < b)].drop(columns=["day"]).to_csv()),
        }
        for name, (a, b) in bounds.items()
    }
    offline, pipes, bundles, (train_df, val_all, test_df) = evaluate_run.run(cfg, df)
    chosen_name = offline["chosen"]
    chosen = bundles[chosen_name]
    week = cfg["period_days"]["train"] // 2
    v1 = train.build_bundle(
        "ridge",
        train_df[train_df.day < week],
        train_df[train_df.day >= week],
        cfg,
        {"data": f"days-0-{week - 1}", "model": "ridge", "features": "v1"},
    )
    replay_df = df[(df.day >= bounds["replay"][0]) & (df.day < bounds["replay"][1])]
    stream, transitions, windows = replay.simulate(replay_df, v1, chosen, cfg)
    monitoring = monitor.run(stream, train_df.distance_km.to_numpy(), cfg, transitions)
    ready_days = [pd.Timestamp(d) for d in monitoring["cohorts"].query("status == 'ready'").cohort_day]
    gate_df = df[df.event_time.dt.normalize().isin(ready_days)]
    history = df[df.day < bounds["test"][1]]
    retrain_report, accepted = retrain.run(history, gate_df, chosen, cfg)
    return {
        "df": df,
        "load_events": load_events,
        "rain_events": rain_events,
        "bounds": bounds,
        "checksums": checksums,
        "offline": offline,
        "chosen": chosen,
        "v1": v1,
        "replay_df": replay_df,
        "stream": stream,
        "transitions": transitions,
        "windows": windows,
        "monitoring": monitoring,
        "retrain_report": retrain_report,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip-load", action="store_true")
    args = parser.parse_args()
    cfg = quick_config() if args.quick else load_config()
    if args.skip_load:
        cfg["load_test"] = {**cfg["load_test"], "profiles_rps": []}
    result = analyse(cfg)
    checksums, offline = result["checksums"], result["offline"]
    load_events, rain_events, chosen, windows = (
        result["load_events"],
        result["rain_events"],
        result["chosen"],
        result["windows"],
    )
    stream, transitions, monitoring, retrain_report = (
        result["stream"],
        result["transitions"],
        result["monitoring"],
        result["retrain_report"],
    )
    replay_df = result["replay_df"]
    chosen_name = offline["chosen"]
    reports = ROOT / "reports" / "quick" if args.quick else ROOT / "reports"
    artifacts = reports / "artifacts" if args.quick else ROOT / "artifacts"
    sample = replay_df.reset_index().iloc[:4000]
    model_timing = benchmark.model_calls(chosen, sample)
    blob = benchmark.bundle_bytes(chosen)
    service_cfg = cfg["service"]
    load_cfg = cfg["load_test"]
    plain_store = EventStore(load_events, rain_events, cfg["regions"])
    no_cache = ForecastService(
        chosen,
        plain_store,
        service_cfg["p95_budget_ms"],
        service_cfg["max_inflight"],
        0.0,
        service_cfg["store_timeout_ms"],
    )
    cached = ForecastService(
        chosen,
        plain_store,
        service_cfg["p95_budget_ms"],
        service_cfg["max_inflight"],
        service_cfg["cache_ttl_s"],
        service_cfg["store_timeout_ms"],
    )
    same = total = 0
    for row in sample.itertuples():
        request = {
            "order_id": int(row.order_id),
            "distance_km": float(row.distance_km),
            "warehouse_id": int(row.warehouse_id),
        }
        first = no_cache.predict(request, row.event_time)
        second = cached.predict(request, row.event_time)
        total += 1
        same += first["forecast_hours"] == second["forecast_hours"]
    cache = {
        "artifact_bytes": len(blob),
        "artifact_memory_bytes": benchmark.bundle_memory(blob),
        "ttl_s": service_cfg["cache_ttl_s"],
        "requests": total,
        "equal_forecasts": same,
        "store_calls_uncached": no_cache.counters["store_calls"],
        "store_calls_cached": cached.counters["store_calls"],
    }
    load = []
    if load_cfg["profiles_rps"]:
        factories = {}
        for mode, ttl in (("before", 0.0), ("after", service_cfg["cache_ttl_s"])):

            def factory(ttl=ttl):
                store = EventStore(
                    load_events,
                    rain_events,
                    cfg["regions"],
                    load_cfg["store_latency_ms"],
                )
                service = ForecastService(
                    chosen,
                    store,
                    service_cfg["p95_budget_ms"],
                    service_cfg["max_inflight"],
                    ttl,
                    service_cfg["store_timeout_ms"],
                    load_cfg["threads"],
                )
                index = {"i": 0}
                rows = sample.iloc[:2000]

                def make_request():
                    row = rows.iloc[index["i"] % len(rows)]
                    index["i"] += 1
                    return service.predict(
                        {
                            "order_id": int(row.order_id),
                            "distance_km": float(row.distance_km),
                            "warehouse_id": int(row.warehouse_id),
                        },
                        row.event_time,
                    )

                return service, make_request

            factories[mode] = factory
        raw = benchmark.compare(
            factories["before"],
            factories["after"],
            load_cfg["profiles_rps"],
            load_cfg["duration_s"],
            load_cfg["warmup_s"],
            load_cfg["repeats"],
            load_cfg["threads"],
        )
        for index, item in enumerate(raw):
            for latency in item.pop("latencies_ms"):
                load.append(
                    {
                        "run": index,
                        "rps": item["rps"],
                        "repeat": item["repeat"],
                        "mode": item["mode"],
                        "latency_ms": latency,
                    }
                )
    else:
        raw = []
    payload = {
        "config": cfg,
        "code_version": code_version(),
        "versions": versions(),
        "checksums": checksums,
        "offline": offline,
        "model_calls": model_timing,
        "cache": cache,
        "load_test": raw,
        "release": {
            "transitions": transitions,
            "windows": windows.to_dict("records"),
            "shadow_mean_abs_diff": [
                w["shadow_mean_abs_diff"] for w in windows.to_dict("records") if w["shadow_mean_abs_diff"] is not None
            ],
        },
        "monitoring": {
            "as_of": monitoring["as_of"],
            "drift_alert_day": monitoring["drift_alert_day"],
            "data_quality_days": monitoring["data_quality_days"],
            "overall": monitoring["overall"],
            "timeline": monitoring["timeline"],
        },
        "retrain": retrain_report,
    }
    write_json(reports / "metrics.json", payload)
    write_text(
        reports / "release_transitions.json",
        json.dumps(transitions, indent=2, default=str),
    )
    windows.to_csv(reports / "release_windows.csv", index=False)
    journal = stream.drop(columns=["event_time", "label_ready_at", "user_share", "latency_base_ms"])
    journal = journal[(journal.order_id <= journal.order_id.iloc[0] + cfg["journal_rows"]) | journal.error]
    write_text(
        reports / "release_journal_sample.csv",
        journal.to_csv(index=False, float_format="%.4f"),
    )
    monitoring["immediate"].to_csv(reports / "monitor_immediate.csv", index=False)
    monitoring["drift"].to_csv(reports / "monitor_drift.csv", index=False)
    monitoring["cohorts"].to_csv(reports / "monitor_cohorts.csv", index=False)
    pd.DataFrame(load).to_csv(reports / "load_raw.csv", index=False)
    manifest = {
        "model": chosen_name,
        "version": chosen["version"],
        "features": chosen["features"],
        "pi": chosen["pi"],
        "warehouses": chosen["warehouses"],
        "code_version": payload["code_version"],
        "versions": payload["versions"],
        "checksums": checksums,
        "config": cfg,
    }
    artifacts.mkdir(parents=True, exist_ok=True)
    joblib.dump(chosen, artifacts / "forecast.joblib")
    write_json(artifacts / "manifest.json", manifest)
    summary_rows = raw
    write_text(
        reports / "tables.md",
        render_tables(
            offline,
            summary_rows,
            windows,
            monitoring,
            retrain_report,
            model_timing,
            cache,
            chosen_name,
        ),
    )
    print(
        json.dumps(
            {
                "chosen": chosen_name,
                "test_mae": offline["test"][chosen_name]["mae"],
                "cache": cache,
                "transitions": [(t["window"], t["from"], t["to"], t["reason"]) for t in transitions],
                "drift_alert_day": monitoring["drift_alert_day"],
                "data_quality_days": monitoring["data_quality_days"],
                "overall": monitoring["overall"],
                "retrain": retrain_report["decision"],
                "load_runs": len(raw),
            },
            indent=1,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
