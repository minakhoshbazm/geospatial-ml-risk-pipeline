"""
Summarize model-comparison uncertainty for paper reporting.

Single temporal-test classifier metrics get bootstrap 95% confidence intervals.
Repeated validation experiments get mean +/- SD across held-out folds/regions/cutoffs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import run_rq1_dynamic_predictors as rq


RESULTS_DIR = Path("results")
N_BOOTSTRAP = 2000
RNG = np.random.default_rng(rq.RANDOM_SEED)


def bootstrap_metric_ci(y_true: np.ndarray, y_prob: np.ndarray, metric: str) -> Dict[str, float]:
    values = []
    n = len(y_true)
    for _ in range(N_BOOTSTRAP):
        idx = RNG.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        pred = (yp >= 0.5).astype(int)
        if metric == "roc_auc":
            values.append(roc_auc_score(yt, yp))
        elif metric == "pr_auc":
            values.append(average_precision_score(yt, yp))
        elif metric == "accuracy":
            values.append(accuracy_score(yt, pred))
        elif metric == "precision":
            values.append(precision_score(yt, pred, zero_division=0))
        elif metric == "recall":
            values.append(recall_score(yt, pred, zero_division=0))
        elif metric == "f1":
            values.append(f1_score(yt, pred, zero_division=0))
        else:
            raise ValueError(metric)
    arr = np.array(values)
    return {
        f"{metric}_boot_mean": float(arr.mean()),
        f"{metric}_ci_low": float(np.quantile(arr, 0.025)),
        f"{metric}_ci_high": float(np.quantile(arr, 0.975)),
    }


def load_modeling_context():
    df = pd.read_csv(rq.find_data_path())
    target, _ = rq.infer_target(df)
    date_col = rq.infer_date_column(df)
    date_series = pd.to_datetime(df[date_col], errors="coerce")
    coords = rq.infer_coordinate_columns(df)
    df, province_col, province_derived = rq.infer_or_derive_province(df, coords)
    inferred = rq.InferredColumns(target, date_col, province_col, coords, province_derived)
    feature_sets = rq.select_feature_sets(df, inferred)
    temporal_metrics = pd.read_csv(RESULTS_DIR / "model_comparison_metrics_temporal_test.csv")
    full_params = json.loads(
        temporal_metrics.loc[
            temporal_metrics["model"] == "Set 4 Full Dynamic Model", "best_params"
        ].iloc[0]
    )
    return df, inferred, feature_sets["Set 4 Full Dynamic Model"], date_series, full_params


def regenerate_classifier_predictions() -> pd.DataFrame:
    df, inferred, features, date_series, full_params = load_modeling_context()
    train_df = df.loc[date_series < rq.TEMPORAL_CUTOFF].copy()
    test_df = df.loc[date_series >= rq.TEMPORAL_CUTOFF].copy()
    y_train = train_df[inferred.target].astype(int)
    y_test = test_df[inferred.target].astype(int)

    model_order = [
        "Dummy prevalence",
        "GLM logistic regression",
        "GAM spline logistic regression",
        "SVM radial basis classifier",
        "BRT gradient boosted trees",
        "Random Forest",
        "XGBoost",
    ]
    rows = []
    for kind in model_order:
        pipe = rq.build_baseline_pipeline(kind, full_params)
        if kind == "XGBoost":
            pipe.set_params(model__scale_pos_weight=rq.scale_pos_weight(y_train))
        pipe.fit(train_df[features], y_train)
        y_prob = pipe.predict_proba(test_df[features])[:, 1]
        for i, (yt, yp) in enumerate(zip(y_test.values, y_prob)):
            rows.append({"model": kind, "row": i, "y_true": int(yt), "y_prob": float(yp)})
    return pd.DataFrame(rows)


def temporal_classifier_ci() -> pd.DataFrame:
    metrics = pd.read_csv(RESULTS_DIR / "baseline_model_comparison_metrics.csv")
    preds = regenerate_classifier_predictions()
    rows = []
    metric_names = ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"]
    for model, g in preds.groupby("model"):
        row = metrics[metrics["model"] == model].iloc[0].to_dict()
        y_true = g["y_true"].to_numpy()
        y_prob = g["y_prob"].to_numpy()
        for metric in metric_names:
            row.update(bootstrap_metric_ci(y_true, y_prob, metric))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "classifier_comparison_bootstrap_ci.csv", index=False)
    return out


def summarize_repeated_validation() -> pd.DataFrame:
    specs = [
        ("Province holdout", "province_holdout_metrics.csv", "province"),
        ("Cell-ID GroupKFold holdout", "cell_id_holdout_metrics.csv", "fold"),
        ("Spatial block holdout", "spatial_block_holdout_metrics.csv", "spatial_block"),
        ("Temporal robustness cutoffs", "temporal_robustness_metrics.csv", "cutoff"),
    ]
    rows = []
    for analysis, filename, unit_col in specs:
        df = pd.read_csv(RESULTS_DIR / filename)
        if df.empty:
            continue
        if "model" in df.columns:
            groups = df.groupby("model")
        else:
            groups = [("Set 4 Full Dynamic Model", df)]
        for model, g in groups:
            row = {
                "analysis": analysis,
                "model": model,
                "validation_unit": unit_col,
                "n_units": g[unit_col].nunique() if unit_col in g.columns else len(g),
            }
            for metric in ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"]:
                row[f"{metric}_mean"] = g[metric].mean()
                row[f"{metric}_sd"] = g[metric].std(ddof=1) if len(g) > 1 else np.nan
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "repeated_validation_mean_sd_summary.csv", index=False)
    return out


def main() -> None:
    ci = temporal_classifier_ci()
    repeated = summarize_repeated_validation()
    cols = [
        "model",
        "roc_auc",
        "roc_auc_ci_low",
        "roc_auc_ci_high",
        "pr_auc",
        "pr_auc_ci_low",
        "pr_auc_ci_high",
        "f1",
        "f1_ci_low",
        "f1_ci_high",
    ]
    print("\nTemporal classifier comparison with bootstrap 95% CI:")
    print(ci[cols].to_string(index=False))
    print("\nRepeated validation mean +/- SD:")
    show_cols = [
        "analysis",
        "model",
        "n_units",
        "roc_auc_mean",
        "roc_auc_sd",
        "pr_auc_mean",
        "pr_auc_sd",
        "f1_mean",
        "f1_sd",
    ]
    print(repeated[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()
