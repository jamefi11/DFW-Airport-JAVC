"""Train, evaluate, save and load the delay models.

Target: ArrDel15 (arrived 15+ minutes late), cancelled and diverted flights excluded.
Split by time, never at random:
    fit        train_start .. day before val_start    (models learn here)
    validation val_start   .. day before test_start   (pick each model's decision threshold)
    test       test_start  .. test_end                (later, unseen months: the reported scores)
"""
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .data import MODELS_DIR, near_holiday

TARGET = "ArrDel15"
# Only information known before departure. Never add DepDelay, TaxiOut, ArrTime, delay causes, etc.
NUMERIC = ["DepHour", "DFWHour", "HourlyFlights", "HolidayWindow", "PrevLegDelay", "LegOfDay",
           "RoutePastRate", "Distance", "CRSElapsedTime"]
CATEGORICAL = ["Reporting_Airline", "Direction", "OtherAirport", "DayOfWeek", "Month"]
FEATURES = NUMERIC + CATEGORICAL
FEATURE_NAMES = {
    "DepHour": "Departure hour", "DFWHour": "Hour at DFW", "HourlyFlights": "Hourly congestion at DFW",
    "HolidayWindow": "Holiday window", "PrevLegDelay": "Aircraft's earlier delay", "LegOfDay": "Place in aircraft's day",
    "RoutePastRate": "Route's past delay rate", "Distance": "Distance", "CRSElapsedTime": "Scheduled flight time",
    "Reporting_Airline": "Airline", "Direction": "Direction", "OtherAirport": "Other airport",
    "DayOfWeek": "Day of week", "Month": "Month",
}
MODELS = {
    "logreg": "Logistic regression",
    "forest": "Random forest",
    "boost": "Gradient boosting",
}
MODEL_NOTES = {
    "logreg": "Linear baseline: easy to explain, each feature adds or subtracts risk on its own.",
    "forest": "Many decision trees voting: captures interactions such as late evening + busy hour.",
    "boost": "Trees built one after another, each fixing the last one's errors: usually the most accurate.",
}


def model_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Flights that operated and have an outcome -> features X and target y."""
    ok = df["Cancelled"].eq(0) & df["Diverted"].eq(0) & df[TARGET].notna()
    X = df.loc[ok, FEATURES].copy()
    X["HolidayWindow"] = X["HolidayWindow"].astype(int)
    for c in ["DayOfWeek", "Month"]:
        X[c] = X[c].astype(int)
    return X, df.loc[ok, TARGET].astype(int)


def make_model(key: str, seed: int = 42) -> Pipeline:
    """Preprocessing + classifier in one pipeline, so raw feature rows go straight in."""
    if key == "logreg":
        num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler())])
        cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100)
        prep = ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])
        return Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=2000))])

    # Tree models: airports and airlines as integer codes (unseen ones become -1).
    num = SimpleImputer(strategy="median", add_indicator=True)
    cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, max_categories=250)
    prep = ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)],
                             verbose_feature_names_out=False).set_output(transform="pandas")
    if key == "forest":
        clf = RandomForestClassifier(n_estimators=150, max_depth=16, min_samples_leaf=20,
                                     n_jobs=-1, random_state=seed)
    elif key == "boost":
        clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, categorical_features=CATEGORICAL,
                                             early_stopping=True, random_state=seed)
    else:
        raise ValueError(f"Unknown model: {key}")
    return Pipeline([("prep", prep), ("clf", clf)])


def best_threshold(y, p) -> float:
    """Probability cut-off that maximizes F1 (balances catching late flights vs false alarms)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.nanargmax(f1[:-1])])


def scores(y, p, thr: float) -> dict:
    pred = (p >= thr).astype(int)
    return {"ROC AUC": roc_auc_score(y, p), "Avg precision": average_precision_score(y, p),
            "Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred)}


def build_lookups(df: pd.DataFrame) -> dict:
    """Values the Predict tab fills in automatically, from the most recent data."""
    last = df["Period"].max()
    recent = df[df["Period"] > last - pd.DateOffset(months=12)]
    routes = (recent.groupby(["Reporting_Airline", "Direction", "OtherAirport"])
              .agg(Flights=("Origin", "size"), Distance=("Distance", "median"),
                   CRSElapsedTime=("CRSElapsedTime", "median")).reset_index())
    slots = recent.drop_duplicates(["FlightDate", "DFWHour"])
    congestion = slots.groupby(["DayOfWeek", "DFWHour"])["HourlyFlights"].median()
    return {
        "routes": routes,
        "route_rate": df[df["Period"] == last].groupby("OtherAirport")[TARGET].mean().to_dict(),
        "congestion": {(int(d), int(h)): float(v) for (d, h), v in congestion.items()},
        "congestion_default": float(slots["HourlyFlights"].median()),
        "data_through": last,
    }


def flight_rows(rows: list[dict], lookups: dict) -> pd.DataFrame:
    """Turn what a user enters into model-ready rows.

    Each row: airline, direction, airport, date, dep_hour, dfw_hour, leg, prev_delay (None if unknown),
    distance, elapsed.
    """
    out = []
    for r in rows:
        date = pd.Timestamp(r["date"])
        dow = date.dayofweek + 1  # BTS: 1 = Monday
        out.append({
            "DepHour": r["dep_hour"], "DFWHour": r["dfw_hour"],
            "HourlyFlights": lookups["congestion"].get((dow, r["dfw_hour"]), lookups["congestion_default"]),
            "HolidayWindow": int(near_holiday(pd.Series([date])).iloc[0]),
            "PrevLegDelay": np.nan if r.get("prev_delay") is None else r["prev_delay"],
            "LegOfDay": r["leg"], "RoutePastRate": lookups["route_rate"].get(r["airport"], np.nan),
            "Distance": r["distance"], "CRSElapsedTime": r["elapsed"],
            "Reporting_Airline": r["airline"], "Direction": r["direction"], "OtherAirport": r["airport"],
            "DayOfWeek": dow, "Month": date.month,
        })
    return pd.DataFrame(out)[FEATURES].astype({"PrevLegDelay": float, "RoutePastRate": float})


def train_all(df: pd.DataFrame, train_start: str, val_start: str, test_start: str, test_end: str,
              sample: int = 400_000, seed: int = 42, out_dir: Path = MODELS_DIR, log=print) -> dict:
    """Fit all models, score them on the later test months, and save everything to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0, t1, t2 = (pd.Timestamp(s) for s in (train_start, val_start, test_start))
    t3 = pd.Timestamp(test_end) + pd.offsets.MonthEnd(0)
    X, y = model_frame(df)
    period = df.loc[X.index, "Period"]
    fit, val, test = period.between(t0, t1 - pd.Timedelta(days=1)), period.between(t1, t2 - pd.Timedelta(days=1)), period.between(t2, t3)
    for name, m in [("fit", fit), ("validation", val), ("test", test)]:
        if m.sum() == 0:
            raise ValueError(f"The {name} period has no flights. Check the dates and the loaded months.")

    Xf, yf = X[fit], y[fit]
    if len(Xf) > sample:
        idx = Xf.sample(sample, random_state=seed).index
        Xf, yf = Xf.loc[idx], yf.loc[idx]
    Xv, yv, Xt, yt = X[val], y[val], X[test], y[test]

    rng = np.random.default_rng(seed)
    curve_idx = np.sort(rng.choice(len(Xt), min(len(Xt), 50_000), replace=False))
    imp_idx = np.sort(rng.choice(len(Xt), min(len(Xt), 20_000), replace=False))
    test_period = period[test]

    results = {
        "trained_at": datetime.now().isoformat(timespec="minutes"),
        "periods": {"fit": (t0, t1 - pd.Timedelta(days=1)), "validation": (t1, t2 - pd.Timedelta(days=1)),
                    "test": (t2, t3)},
        "rows": {"fit_available": int(fit.sum()), "fit_used": len(Xf), "validation": len(Xv), "test": len(Xt)},
        "base_rate": {"fit": float(yf.mean()), "test": float(yt.mean())},
        "y_curve": yt.to_numpy()[curve_idx], "period_curve": test_period.to_numpy()[curve_idx],
        "models": {},
    }
    for key, label in MODELS.items():
        log(f"Training {label} on {len(Xf):,} flights…")
        model = make_model(key, seed).fit(Xf, yf)
        thr = best_threshold(yv, model.predict_proba(Xv)[:, 1])
        p = model.predict_proba(Xt)[:, 1]
        monthly = (pd.DataFrame({"Period": test_period.to_numpy(), "y": yt.to_numpy(), "p": p})
                   .groupby("Period").apply(lambda g: roc_auc_score(g["y"], g["p"]) if g["y"].nunique() > 1 else np.nan,
                                            include_groups=False))
        log(f"  scoring which features matter…")
        imp = permutation_importance(model, Xt.iloc[imp_idx], yt.iloc[imp_idx], scoring="roc_auc",
                                     n_repeats=3, random_state=seed)
        results["models"][key] = {
            "label": label, "threshold": thr, "scores": scores(yt, p, thr),
            "p_curve": p[curve_idx], "monthly_auc": monthly,
            "importance": pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False),
        }
        joblib.dump(model, out_dir / f"{key}.joblib", compress=3)
        log(f"  test ROC AUC {results['models'][key]['scores']['ROC AUC']:.3f}")

    joblib.dump(results, out_dir / "results.joblib")
    joblib.dump(build_lookups(df), out_dir / "lookups.joblib")
    log(f"Saved models and results to {out_dir}")
    return results


def load_saved(out_dir: Path = MODELS_DIR) -> tuple[dict, dict, dict] | None:
    """(models, results, lookups) from out_dir, or None if training has not run yet."""
    out_dir = Path(out_dir)
    if not (out_dir / "results.joblib").exists():
        return None
    models = {k: joblib.load(out_dir / f"{k}.joblib") for k in MODELS if (out_dir / f"{k}.joblib").exists()}
    return models, joblib.load(out_dir / "results.joblib"), joblib.load(out_dir / "lookups.joblib")
