"""Train and evaluate the podium predictor.

Two models:
  * "form"      : only information known BEFORE qualifying (recent form, team strength, circuit history)
  * "with_grid" : the same plus qualifying position

Evaluation is time-based: train on earlier seasons, test on the latest season (the model never
sees the future). Metrics are per race: how many of the real top three are in the model's top
three picks, compared with simple baselines.

    python src/train.py                 # test on the latest season in the data
    python src/train.py --test-year 2025
"""
import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import brier_score_loss, roc_auc_score

from features import FORM_FEATURES, GRID_FEATURES

TABLE = Path("data/processed/model_table.parquet")
MODEL_DIR = Path("models")
PARAMS = dict(
    n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
    colsample_bytree=0.8, min_child_weight=5, reg_lambda=2.0,
    objective="binary:logistic", eval_metric="logloss", random_state=42,
)


def top3_hits(df: pd.DataFrame, score_col: str) -> pd.Series:
    """Per race: how many of the 3 real podium finishers are among the 3 highest-scored drivers."""
    def one(g):
        picks = g.nlargest(3, score_col)
        return int(picks.podium.sum())
    return df.groupby("session_key").apply(one, include_groups=False)


def summarize(hits: pd.Series) -> dict:
    return {
        "avg_correct_of_3": round(float(hits.mean()), 3),
        "all_3_correct_pct": round(float((hits == 3).mean() * 100), 1),
        "at_least_2_correct_pct": round(float((hits >= 2).mean() * 100), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-year", type=int, default=None)
    args = ap.parse_args()

    df = pd.read_parquet(TABLE)
    df = df[df.position.notna()].copy()                       # classified rows only
    test_year = args.test_year or int(df.year.max())
    train = df[df.year < test_year]
    test = df[df.year == test_year].copy()
    # drop rows with no history at all (a driver's very first race)
    print(f"train: {train.session_key.nunique()} races ({sorted(train.year.unique())}) | "
          f"test: {test.session_key.nunique()} races ({test_year})")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("f1-podium-predictor")
    MODEL_DIR.mkdir(exist_ok=True)
    report = {"test_year": test_year, "test_races": int(test.session_key.nunique())}

    # ---- baselines (no learning)
    base = test.copy()
    base["score_grid"] = -base["grid"].fillna(30)
    base["score_points"] = base["season_points_before"].fillna(0) + 0.001 * base["drv_form_points"].fillna(0)
    report["baseline_top3_on_grid"] = summarize(top3_hits(base, "score_grid"))
    report["baseline_championship_order"] = summarize(top3_hits(base, "score_points"))

    for name, feats in (("form", FORM_FEATURES), ("with_grid", GRID_FEATURES)):
        tr = train.dropna(subset=["drv_form_points"]).copy()
        if name == "with_grid":
            tr = tr.dropna(subset=["grid"])
        with mlflow.start_run(run_name=name):
            model = xgb.XGBClassifier(**PARAMS)
            model.fit(tr[feats], tr["podium"])
            test[f"p_{name}"] = model.predict_proba(test[feats])[:, 1]
            hits = top3_hits(test, f"p_{name}")
            m = summarize(hits)
            m["auc"] = round(float(roc_auc_score(test.podium, test[f"p_{name}"])), 3)
            m["brier"] = round(float(brier_score_loss(test.podium, test[f"p_{name}"])), 4)
            report[name] = m
            mlflow.log_params({**PARAMS, "features": ",".join(feats), "test_year": test_year})
            mlflow.log_metrics({k: float(v) for k, v in m.items()})
            model.save_model(MODEL_DIR / f"podium_{name}.json")
            imp = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False)
            report[f"{name}_feature_importance"] = imp.round(3).to_dict()

    Path(f"models/metrics_{test_year}.json").write_text(json.dumps(report, indent=2))
    if test_year != int(df.year.max()):
        print(json.dumps({k: v for k, v in report.items() if "importance" not in k}, indent=2))
        return  # backtest only: don't overwrite the final models

    # final models: refit on ALL data (train + test season) for use on future races
    for name, feats in (("form", FORM_FEATURES), ("with_grid", GRID_FEATURES)):
        full = df.dropna(subset=["drv_form_points"])
        if name == "with_grid":
            full = full.dropna(subset=["grid"])
        final = xgb.XGBClassifier(**PARAMS).fit(full[feats], full["podium"])
        final.save_model(MODEL_DIR / f"podium_{name}_final.json")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
