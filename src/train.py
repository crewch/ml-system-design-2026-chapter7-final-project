import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

FEATURES = ["distance_km", "load", "load_missing", "rain", "rain_missing"]
LADDER = ["median", "ridge", "hgb"]
STEP_FIXES = {
    "median": "константа: не видит расстояние и загрузку",
    "ridge": "линейная модель: не ловит обрезку шума у границ 1 и 168 часов",
    "hgb": "бустинг: может не дать измеримой прибавки на линейном правиле",
}


def matrix(df, features=FEATURES):
    return df[features].astype(float)


def spec(name, cfg):
    if name == "median":
        return DummyRegressor(strategy="median")
    if name == "ridge":
        return Ridge(alpha=cfg["models"]["ridge_alpha"])
    params = cfg["models"][name]
    return HistGradientBoostingRegressor(
        max_iter=params["max_iter"],
        learning_rate=params["learning_rate"],
        max_leaf_nodes=params["max_leaf_nodes"],
        early_stopping=False,
        random_state=cfg["seed"],
    )


def fit(name, df, cfg, features=FEATURES):
    pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("model", clone(spec(name, cfg))),
        ]
    )
    pipe.fit(matrix(df, features), df.actual_hours.to_numpy())
    return pipe


def predict(pipe, df, features=FEATURES):
    return pipe.predict(matrix(df, features))


def build_bundle(name, train_df, cal_df, cfg, version, features=FEATURES):
    pipe = fit(name, train_df, cfg, features)
    residuals = cal_df.actual_hours.to_numpy() - predict(pipe, cal_df, features)
    lo, hi = np.quantile(residuals, cfg["eval"]["pi"])
    return {
        "model": pipe,
        "features": list(features),
        "pi": [float(lo), float(hi)],
        "warehouses": sorted(int(w) for w in train_df.warehouse_id.unique()),
        "version": version,
    }


def manual_features(row, bundle):
    medians = bundle["model"].named_steps["impute"].statistics_
    values = []
    for value, median in zip(row, medians, strict=True):
        values.append(float(median) if not np.isfinite(value) else float(value))
    return np.array(values)


def choose(ladder_scores, cfg):
    order = [name for name in LADDER if name in ladder_scores]
    best = order[0]
    for name in order[1:]:
        if ladder_scores[best]["mae"] - ladder_scores[name]["mae"] > cfg["select"]["min_gain"]:
            best = name
    return best
