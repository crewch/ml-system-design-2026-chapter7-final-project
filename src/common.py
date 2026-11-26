import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "default.json"


def load_config(path=None, **overrides):
    cfg = json.loads(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key] = {**cfg[key], **value}
        else:
            cfg[key] = value
    return cfg


def quick_config():
    cfg = load_config(
        orders_per_day=200,
        replay_orders_per_day=1000,
        models={"hgb": {"max_iter": 40, "learning_rate": 0.05, "max_leaf_nodes": 15}},
        eval={"bootstrap": 200},
        load_test={"profiles_rps": [20], "duration_s": 1, "warmup_s": 1, "repeats": 1},
        release={"min_window_requests": 50, "min_v2_requests": 50},
    )
    return cfg


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def code_version():
    digest = hashlib.sha256()
    for path in sorted((ROOT / "src").glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def period_bounds(cfg):
    bounds = {}
    start_day = 0
    for name, days in cfg["period_days"].items():
        bounds[name] = (start_day, start_day + days)
        start_day += days
    return bounds


def period_days(cfg):
    bounds = period_bounds(cfg)
    return {name: list(range(a, b)) for name, (a, b) in bounds.items()}


def versions():
    import importlib.metadata as md

    return {name: md.version(name) for name in ("numpy", "pandas", "scikit-learn", "fastapi", "pydantic")}
