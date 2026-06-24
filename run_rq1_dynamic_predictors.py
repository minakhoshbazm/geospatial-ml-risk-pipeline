"""
RQ1 Dynamic Predictors: XGBoost feature-set comparison for HPAI risk modeling.

The script is deliberately leakage-aware:
- The final temporal test set is split before any modeling.
- Fold-level imputation, near-zero variance filtering, and correlation filtering
  are implemented as a scikit-learn transformer inside the GridSearchCV pipeline.
- Province holdout uses only the pre-cutoff training/development data.
"""

from __future__ import annotations

import json
import gc
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.cluster import DBSCAN
from xgboost import XGBClassifier


RANDOM_SEED = 42
TEMPORAL_CUTOFF = pd.Timestamp("2025-10-27")
CORRELATION_CUTOFF = 0.90
MIN_CLASS_COUNT = 5

DATA_CANDIDATES = [
    Path("Final_Geospatial_Modeling_Data_with_Coords.csv"),
    Path("data/Final_Geospatial_Modeling_Data_with_Coords.csv"),
]
RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"
MODELS_DIR = RESULTS_DIR / "final_xgboost_models"


FEATURE_SET_PATTERNS = {
    "Set 1 Static Baseline": [
        r"^dist_highway_km$",
        r"^road_dens_",
        r"^dist_seasonal_km$",
        r"^dist_permanent_km$",
        r"^seasonal_frac_rkm$",
        r"^permanent_frac_rkm$",
        r"^log10_ch_",
        r"^log10_dk_",
        r"^phi_index_",
        r"^built_",
    ],
    "Set 2 Static + Weather": [
        r"^dist_highway_km$",
        r"^road_dens_",
        r"^dist_seasonal_km$",
        r"^dist_permanent_km$",
        r"^seasonal_frac_rkm$",
        r"^permanent_frac_rkm$",
        r"^log10_ch_",
        r"^log10_dk_",
        r"^phi_index_",
        r"^built_",
        r"^temp_mean_c_",
        r"^precip_mm_",
        r"^wind_spd_ms_",
        r"^wind_dir_deg_",
    ],
    "Set 3 Static + Weather + Dynamic Satellite": [
        r"^dist_highway_km$",
        r"^road_dens_",
        r"^dist_seasonal_km$",
        r"^dist_permanent_km$",
        r"^seasonal_frac_rkm$",
        r"^permanent_frac_rkm$",
        r"^log10_ch_",
        r"^log10_dk_",
        r"^phi_index_",
        r"^built_",
        r"^temp_mean_c_",
        r"^precip_mm_",
        r"^wind_spd_ms_",
        r"^wind_dir_deg_",
        r"^NDVI_",
        r"^water_",
        r"^flooded_vegetation_",
        r"^crops_",
        r"^snow_and_ice_",
    ],
    "Set 4 Full Dynamic Model": [
        r"^dist_highway_km$",
        r"^road_dens_",
        r"^dist_seasonal_km$",
        r"^dist_permanent_km$",
        r"^seasonal_frac_rkm$",
        r"^permanent_frac_rkm$",
        r"^log10_ch_",
        r"^log10_dk_",
        r"^phi_index_",
        r"^built_",
        r"^temp_mean_c_",
        r"^precip_mm_",
        r"^wind_spd_ms_",
        r"^wind_dir_deg_",
        r"^NDVI_",
        r"^water_",
        r"^flooded_vegetation_",
        r"^crops_",
        r"^snow_and_ice_",
        r"^log_wb_",
        r"^log_dist_",
    ],
}

GROUP_PATTERNS = {
    "Static poultry density/diversity": [r"^log10_ch_", r"^log10_dk_", r"^phi_index_"],
    "Road accessibility": [r"^dist_highway_km$", r"^road_dens_"],
    "Static water/wetland proximity": [
        r"^dist_seasonal_km$",
        r"^dist_permanent_km$",
        r"^seasonal_frac_rkm$",
        r"^permanent_frac_rkm$",
    ],
    "Weather windows": [r"^temp_mean_c_", r"^precip_mm_", r"^wind_spd_ms_", r"^wind_dir_deg_"],
    "Dynamic satellite land-cover": [
        r"^water_",
        r"^flooded_vegetation_",
        r"^crops_",
        r"^snow_and_ice_",
    ],
    "NDVI dynamics": [r"^NDVI_"],
    "Wild bird abundance lags": [r"^log_wb_"],
    "Recent outbreak distance": [r"^log_dist_"],
    "Built infrastructure": [r"^built_"],
}


@dataclass
class InferredColumns:
    target: str
    date: str
    province: Optional[str]
    coordinates: List[str]
    province_was_derived: bool


class FoldPreprocessor(BaseEstimator, TransformerMixin):
    """Median imputation, near-zero variance removal, and correlation filtering."""

    def __init__(self, corr_cutoff: float = CORRELATION_CUTOFF, variance_threshold: float = 1e-12):
        self.corr_cutoff = corr_cutoff
        self.variance_threshold = variance_threshold

    def fit(self, X: pd.DataFrame, y=None):
        X = pd.DataFrame(X).copy()
        self.input_features_ = list(X.columns)
        self.medians_ = X.median(numeric_only=True)
        X_imp = X.fillna(self.medians_)

        variances = X_imp.var(axis=0, ddof=0)
        self.nzv_removed_ = variances[variances <= self.variance_threshold].index.tolist()
        after_nzv = [c for c in X_imp.columns if c not in self.nzv_removed_]
        X_nzv = X_imp[after_nzv]

        self.corr_removed_ = []
        if X_nzv.shape[1] > 1:
            corr = X_nzv.corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            self.corr_removed_ = [c for c in upper.columns if any(upper[c] > self.corr_cutoff)]

        self.retained_features_ = [c for c in after_nzv if c not in self.corr_removed_]
        return self

    def transform(self, X: pd.DataFrame):
        X = pd.DataFrame(X).copy()
        X = X.reindex(columns=self.input_features_)
        X_imp = X.fillna(self.medians_)
        return X_imp[self.retained_features_].to_numpy()

    def get_feature_names_out(self, input_features=None):
        return np.array(self.retained_features_)


def find_data_path() -> Path:
    for path in DATA_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find CSV in: {DATA_CANDIDATES}")


def ensure_output_dirs() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def infer_target(df: pd.DataFrame) -> Tuple[Optional[str], List[str]]:
    binary_cols = []
    for col in df.columns:
        values = set(df[col].dropna().unique().tolist())
        if len(values) == 2:
            binary_cols.append(col)

    preferred = [
        c
        for c in binary_cols
        if any(token in c.lower() for token in ["status", "outbreak", "case", "positive", "label", "target", "presence"])
    ]
    if len(preferred) == 1:
        return preferred[0], binary_cols
    if len(binary_cols) == 1:
        return binary_cols[0], binary_cols
    return None, binary_cols


def infer_date_column(df: pd.DataFrame) -> str:
    candidates = [c for c in df.columns if "date" in c.lower() or "time" in c.lower()]
    parsed_counts = {}
    for col in candidates:
        parsed_counts[col] = pd.to_datetime(df[col], errors="coerce").notna().sum()
    if parsed_counts:
        return max(parsed_counts, key=parsed_counts.get)
    raise ValueError("No temporal column could be inferred.")


def infer_coordinate_columns(df: pd.DataFrame) -> List[str]:
    lower_map = {c.lower(): c for c in df.columns}
    coords = []
    for key in ["longitude", "lon", "x"]:
        if key in lower_map:
            coords.append(lower_map[key])
            break
    for key in ["latitude", "lat", "y"]:
        if key in lower_map:
            coords.append(lower_map[key])
            break
    return coords


def infer_or_derive_province(df: pd.DataFrame, coords: List[str]) -> Tuple[pd.DataFrame, Optional[str], bool]:
    province_candidates = [
        c
        for c in df.columns
        if any(token in c.lower() for token in ["province", "prov", "region", "state", "admin", "prname"])
    ]
    if province_candidates:
        return df, province_candidates[0], False

    lon_col = next((c for c in coords if c.lower() in {"longitude", "lon", "x"}), None)
    lat_col = next((c for c in coords if c.lower() in {"latitude", "lat", "y"}), None)
    if not lon_col or not lat_col:
        return df, None, False

    def province_from_bounds(row) -> str:
        lon = row[lon_col]
        lat = row[lat_col]
        if -95.2 <= lon <= -74.0 and 41.5 <= lat <= 56.9:
            return "Ontario"
        if -79.8 <= lon <= -57.0 and 44.9 <= lat <= 62.6:
            return "Quebec"
        if -139.2 <= lon <= -114.0 and 48.0 <= lat <= 60.1:
            return "British Columbia"
        if -120.1 <= lon <= -109.8 and 48.9 <= lat <= 60.1:
            return "Alberta"
        return "Other"

    df = df.copy()
    df["province_region_derived"] = df.apply(province_from_bounds, axis=1)
    return df, "province_region_derived", True


def print_inspection(df: pd.DataFrame, cols: InferredColumns, date_series: pd.Series) -> None:
    summary = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(df[c].dtype) for c in df.columns],
            "missing": [int(df[c].isna().sum()) for c in df.columns],
            "n_unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
        }
    )
    print("\n================ DATA INSPECTION ================")
    print(f"Dataset shape: {df.shape}")
    print("\nColumn summary:")
    print(summary.to_string(index=False))
    print(f"\nInferred target column: {cols.target}")
    print(f"Inferred temporal column: {cols.date}")
    print(f"Inferred coordinate columns: {cols.coordinates}")
    if cols.province:
        suffix = " (derived from coordinates)" if cols.province_was_derived else ""
        print(f"Inferred province/region column: {cols.province}{suffix}")
    else:
        print("Inferred province/region column: None")
    print("\nClass balance:")
    print(df[cols.target].value_counts(dropna=False).to_string())
    print(f"\nTotal samples: {len(df)}")
    print(f"Positive samples: {int((df[cols.target] == 1).sum())}")
    print(f"Negative samples: {int((df[cols.target] == 0).sum())}")
    if cols.province:
        print("\nSamples per province/region:")
        print(df[cols.province].value_counts(dropna=False).to_string())
    print("\nSamples before/after temporal split:")
    print(f"Before {TEMPORAL_CUTOFF.date()}: {int((date_series < TEMPORAL_CUTOFF).sum())}")
    print(f"On/after {TEMPORAL_CUTOFF.date()}: {int((date_series >= TEMPORAL_CUTOFF).sum())}")


def is_leakage_column(col: str, inferred: InferredColumns) -> bool:
    lower = col.lower()
    explicit = {inferred.target, inferred.date, *(inferred.coordinates)}
    if inferred.province:
        explicit.add(inferred.province)
    if col in explicit:
        return True
    if lower.startswith("unnamed") or lower in {"index", "row_index", "rowid", "row_id"}:
        return True
    leakage_tokens = [
        "id",
        "geometry",
        "geom",
        "wkt",
        "longitude",
        "latitude",
        "coord",
        "date",
        "province",
        "region",
        "status",
        "outbreak",
        "label",
        "target",
    ]
    return any(token in lower for token in leakage_tokens)


def select_feature_sets(df: pd.DataFrame, inferred: InferredColumns) -> Dict[str, List[str]]:
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    feature_sets = {}
    for name, patterns in FEATURE_SET_PATTERNS.items():
        selected = []
        for col in numeric_cols:
            if is_leakage_column(col, inferred):
                continue
            if any(re.search(pattern, col) for pattern in patterns):
                selected.append(col)
        feature_sets[name] = selected
        print(f"\n{name}: {len(selected)} predictors before preprocessing")
        for feature in selected:
            print(f"  {feature}")
    return feature_sets


def scale_pos_weight(y: pd.Series) -> float:
    positives = int((y == 1).sum())
    negatives = int((y == 0).sum())
    return negatives / positives if positives else 1.0


def build_pipeline(params: Optional[dict] = None) -> Pipeline:
    xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "random_state": RANDOM_SEED,
        "n_jobs": 1,
        "tree_method": "hist",
    }
    if params:
        xgb_params.update(params)
    return Pipeline(
        [
            ("preprocess", FoldPreprocessor(corr_cutoff=CORRELATION_CUTOFF)),
            ("model", XGBClassifier(**xgb_params)),
        ]
    )


def fit_evaluate_xgb(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    features: List[str],
    target: str,
    params: dict,
    label: str,
    extra: Optional[dict] = None,
) -> Tuple[dict, pd.DataFrame]:
    """Fit leakage-controlled XGBoost on one split and return metrics/predictions."""
    y_train = train_df[target].astype(int)
    y_eval = eval_df[target].astype(int)
    pipe = build_pipeline(params)
    pipe.set_params(model__scale_pos_weight=scale_pos_weight(y_train))
    pipe.fit(train_df[features], y_train)
    report = preprocessing_report(pipe, label)
    y_prob = pipe.predict_proba(eval_df[features])[:, 1]

    metrics = metric_dict(y_eval, y_prob)
    metrics.update(
        {
            "experiment": label,
            "n_train": len(train_df),
            "n_evaluation": len(eval_df),
            "n_predictors_before": report["n_before"],
            "n_after_nzv": report["n_after_nzv"],
            "n_after_corr": report["n_after_corr"],
        }
    )
    if extra:
        metrics.update(extra)

    pred = pd.DataFrame(
        {
            "experiment": label,
            "row_index": eval_df.index,
            "y_true": y_eval.values,
            "y_prob": y_prob,
            "y_pred": (y_prob >= 0.5).astype(int),
        }
    )
    if extra:
        for key, value in extra.items():
            pred[key] = value
    gc.collect()
    return metrics, pred


def metric_dict(y_true: pd.Series, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "roc_auc": np.nan,
        "pr_auc": np.nan,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
        metrics["pr_auc"] = average_precision_score(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    metrics.update(
        {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        }
    )
    return metrics


def tune_model(X_train: pd.DataFrame, y_train: pd.Series) -> GridSearchCV:
    pipeline = build_pipeline()
    pipeline.set_params(model__scale_pos_weight=scale_pos_weight(y_train))
    grid = {
        "model__n_estimators": [200, 500],
        "model__max_depth": [3, 5],
        "model__learning_rate": [0.03, 0.1],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.8, 1.0],
        "model__reg_lambda": [1, 5],
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=1,
        refit=True,
        verbose=0,
    )
    search.fit(X_train, y_train)
    return search


def stripped_best_params(best_params: dict) -> dict:
    return {k.replace("model__", ""): v for k, v in best_params.items()}


def preprocessing_report(pipe: Pipeline, model_name: str) -> dict:
    pre: FoldPreprocessor = pipe.named_steps["preprocess"]
    print(f"\nPreprocessing report for {model_name}:")
    print(f"  Before preprocessing: {len(pre.input_features_)}")
    print(f"  After NZV filtering: {len(pre.input_features_) - len(pre.nzv_removed_)}")
    print(f"  After correlation filtering: {len(pre.retained_features_)}")
    print(f"  NZV removed: {pre.nzv_removed_}")
    print(f"  Correlation removed: {pre.corr_removed_}")
    return {
        "n_before": len(pre.input_features_),
        "n_after_nzv": len(pre.input_features_) - len(pre.nzv_removed_),
        "n_after_corr": len(pre.retained_features_),
        "nzv_removed": pre.nzv_removed_,
        "corr_removed": pre.corr_removed_,
        "retained": pre.retained_features_,
    }


def feature_importance_frame(pipe: Pipeline, model_name: str) -> pd.DataFrame:
    features = pipe.named_steps["preprocess"].retained_features_
    importances = pipe.named_steps["model"].feature_importances_
    return pd.DataFrame({"model": model_name, "feature": features, "importance": importances})


def run_temporal_models(
    df: pd.DataFrame,
    inferred: InferredColumns,
    feature_sets: Dict[str, List[str]],
    date_series: pd.Series,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Pipeline], pd.DataFrame]:
    train_mask = date_series < TEMPORAL_CUTOFF
    test_mask = date_series >= TEMPORAL_CUTOFF
    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()
    y_train = train_df[inferred.target].astype(int)
    y_test = test_df[inferred.target].astype(int)

    metrics_rows = []
    selected_rows = []
    prediction_rows = []
    models = {}
    importance_frames = []

    for model_name, features in feature_sets.items():
        print(f"\n================ TEMPORAL MODEL: {model_name} ================")
        X_train = train_df[features]
        X_test = test_df[features]
        search = tune_model(X_train, y_train)
        print(f"Best PR-AUC CV score: {search.best_score_:.4f}")
        print(f"Best parameters: {json.dumps(stripped_best_params(search.best_params_), sort_keys=True)}")

        final_params = stripped_best_params(search.best_params_)
        final_pipe = build_pipeline(final_params)
        final_pipe.set_params(model__scale_pos_weight=scale_pos_weight(y_train))
        final_pipe.fit(X_train, y_train)
        report = preprocessing_report(final_pipe, model_name)

        y_prob = final_pipe.predict_proba(X_test)[:, 1]
        metrics = metric_dict(y_test, y_prob)
        metrics.update(
            {
                "model": model_name,
                "n_train": len(train_df),
                "n_test": len(test_df),
                "n_predictors_before": report["n_before"],
                "n_after_nzv": report["n_after_nzv"],
                "n_after_corr": report["n_after_corr"],
                "best_cv_pr_auc": search.best_score_,
                "best_params": json.dumps(final_params, sort_keys=True),
            }
        )
        metrics_rows.append(metrics)

        for feature in report["retained"]:
            selected_rows.append({"model": model_name, "feature": feature, "selected_final_temporal": True})

        pred_base = test_df[[inferred.target, inferred.date]].copy()
        pred_base["model"] = model_name
        pred_base["row_index"] = test_df.index
        pred_base["y_true"] = y_test.values
        pred_base["y_prob"] = y_prob
        pred_base["y_pred"] = (y_prob >= 0.5).astype(int)
        if inferred.province:
            pred_base["province_region"] = test_df[inferred.province].values
        for coord in inferred.coordinates:
            pred_base[coord] = test_df[coord].values
        prediction_rows.append(pred_base)

        joblib.dump(final_pipe, MODELS_DIR / f"{safe_name(model_name)}.joblib")
        models[model_name] = final_pipe
        importance_frames.append(feature_importance_frame(final_pipe, model_name))

    return (
        pd.DataFrame(metrics_rows),
        pd.DataFrame(selected_rows),
        pd.concat(prediction_rows, ignore_index=True),
        models,
        pd.concat(importance_frames, ignore_index=True),
    )


def run_province_holdout(
    df: pd.DataFrame,
    inferred: InferredColumns,
    feature_sets: Dict[str, List[str]],
    date_series: pd.Series,
    temporal_metrics: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not inferred.province:
        print("\nNo province/region column available; province holdout skipped.")
        return pd.DataFrame(), pd.DataFrame()

    train_df = df.loc[date_series < TEMPORAL_CUTOFF].copy()
    target_provinces = ["Ontario", "Quebec", "British Columbia", "Alberta"]
    metrics_rows = []
    prediction_rows = []

    best_params_by_model = {
        row["model"]: json.loads(row["best_params"]) for _, row in temporal_metrics.iterrows()
    }

    for province in target_provinces:
        if province not in set(train_df[inferred.province].dropna().unique()):
            print(f"\nProvince holdout skipped for {province}: province not available.")
            continue

        val_mask = train_df[inferred.province] == province
        val_df = train_df.loc[val_mask].copy()
        fit_df = train_df.loc[~val_mask].copy()
        val_counts = val_df[inferred.target].value_counts().to_dict()
        fit_counts = fit_df[inferred.target].value_counts().to_dict()
        if min(val_counts.get(0, 0), val_counts.get(1, 0)) < MIN_CLASS_COUNT:
            print(f"\nProvince holdout skipped for {province}: validation class counts too small {val_counts}.")
            continue
        if min(fit_counts.get(0, 0), fit_counts.get(1, 0)) < MIN_CLASS_COUNT:
            print(f"\nProvince holdout skipped for {province}: training class counts too small {fit_counts}.")
            continue

        for model_name, features in feature_sets.items():
            print(f"\nProvince holdout: {province} | {model_name}")
            X_fit = fit_df[features]
            y_fit = fit_df[inferred.target].astype(int)
            X_val = val_df[features]
            y_val = val_df[inferred.target].astype(int)

            pipe = build_pipeline(best_params_by_model[model_name])
            pipe.set_params(model__scale_pos_weight=scale_pos_weight(y_fit))
            pipe.fit(X_fit, y_fit)
            report = preprocessing_report(pipe, f"{model_name} | holdout {province}")

            y_prob = pipe.predict_proba(X_val)[:, 1]
            metrics = metric_dict(y_val, y_prob)
            metrics.update(
                {
                    "province": province,
                    "model": model_name,
                    "n_train": len(fit_df),
                    "n_validation": len(val_df),
                    "n_predictors_before": report["n_before"],
                    "n_after_nzv": report["n_after_nzv"],
                    "n_after_corr": report["n_after_corr"],
                }
            )
            metrics_rows.append(metrics)

            pred = val_df[[inferred.target, inferred.date, inferred.province]].copy()
            pred["province"] = province
            pred["model"] = model_name
            pred["row_index"] = val_df.index
            pred["y_true"] = y_val.values
            pred["y_prob"] = y_prob
            pred["y_pred"] = (y_prob >= 0.5).astype(int)
            prediction_rows.append(pred)

    metrics_df = pd.DataFrame(metrics_rows)
    pred_df = pd.concat(prediction_rows, ignore_index=True) if prediction_rows else pd.DataFrame()
    return metrics_df, pred_df


def features_without_groups(features: List[str], group_names: List[str]) -> List[str]:
    patterns = []
    for group in group_names:
        patterns.extend(GROUP_PATTERNS[group])
    return [f for f in features if not any(re.search(pattern, f) for pattern in patterns)]


def run_group_ablation(
    df: pd.DataFrame,
    inferred: InferredColumns,
    full_features: List[str],
    date_series: pd.Series,
    full_params: dict,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Remove one conceptual feature group at a time from Set 4."""
    train_df = df.loc[date_series < TEMPORAL_CUTOFF].copy()
    test_df = df.loc[date_series >= TEMPORAL_CUTOFF].copy()
    ablations = {
        "Full model": full_features,
        "Minus poultry density/diversity": features_without_groups(full_features, ["Static poultry density/diversity"]),
        "Minus weather": features_without_groups(full_features, ["Weather windows"]),
        "Minus dynamic satellite": features_without_groups(
            full_features, ["Dynamic satellite land-cover", "NDVI dynamics"]
        ),
        "Minus wild bird abundance": features_without_groups(full_features, ["Wild bird abundance lags"]),
        "Minus recent outbreak distance": features_without_groups(full_features, ["Recent outbreak distance"]),
        "Minus road and built infrastructure": features_without_groups(
            full_features, ["Road accessibility", "Built infrastructure"]
        ),
    }
    metrics_rows, prediction_rows = [], []
    for name, features in ablations.items():
        print(f"\n================ GROUP ABLATION: {name} ================")
        metrics, pred = fit_evaluate_xgb(
            train_df,
            test_df,
            features,
            inferred.target,
            full_params,
            name,
            {"analysis": "group_ablation"},
        )
        metrics["removed_group"] = name.replace("Minus ", "") if name.startswith("Minus ") else "None"
        metrics_rows.append(metrics)
        prediction_rows.append(pred)
    return pd.DataFrame(metrics_rows), pd.concat(prediction_rows, ignore_index=True)


def run_cell_holdout(
    df: pd.DataFrame,
    inferred: InferredColumns,
    features: List[str],
    date_series: pd.Series,
    full_params: dict,
) -> pd.DataFrame:
    """GroupKFold by cell_id on the pre-cutoff development data."""
    if "cell_id" not in df.columns:
        print("\nCell-level holdout skipped: no cell_id column.")
        return pd.DataFrame()
    dev_df = df.loc[date_series < TEMPORAL_CUTOFF].copy()
    groups = dev_df["cell_id"]
    n_splits = min(5, groups.nunique())
    rows = []
    for fold, (train_idx, val_idx) in enumerate(GroupKFold(n_splits=n_splits).split(dev_df, dev_df[inferred.target], groups), 1):
        train_df = dev_df.iloc[train_idx].copy()
        val_df = dev_df.iloc[val_idx].copy()
        counts = val_df[inferred.target].value_counts().to_dict()
        if min(counts.get(0, 0), counts.get(1, 0)) < MIN_CLASS_COUNT:
            print(f"\nCell holdout fold {fold} skipped: validation class counts too small {counts}.")
            continue
        print(f"\n================ CELL-ID HOLDOUT FOLD {fold} ================")
        metrics, _ = fit_evaluate_xgb(
            train_df,
            val_df,
            features,
            inferred.target,
            full_params,
            f"cell_holdout_fold_{fold}",
            {"analysis": "cell_id_holdout", "fold": fold},
        )
        rows.append(metrics)
    return pd.DataFrame(rows)


def add_spatial_blocks(df: pd.DataFrame, coords: List[str], n_bins: int = 4) -> Optional[pd.Series]:
    lon_col = next((c for c in coords if c.lower() in {"longitude", "lon", "x"}), None)
    lat_col = next((c for c in coords if c.lower() in {"latitude", "lat", "y"}), None)
    if not lon_col or not lat_col:
        return None
    lon_bin = pd.qcut(df[lon_col], q=n_bins, labels=False, duplicates="drop")
    lat_bin = pd.qcut(df[lat_col], q=n_bins, labels=False, duplicates="drop")
    return lon_bin.astype(str) + "_" + lat_bin.astype(str)


def run_spatial_block_holdout(
    df: pd.DataFrame,
    inferred: InferredColumns,
    features: List[str],
    date_series: pd.Series,
    full_params: dict,
) -> pd.DataFrame:
    """Hold out coordinate-defined spatial blocks inside the development period."""
    dev_df = df.loc[date_series < TEMPORAL_CUTOFF].copy()
    blocks = add_spatial_blocks(dev_df, inferred.coordinates)
    if blocks is None:
        print("\nSpatial block holdout skipped: coordinate columns unavailable.")
        return pd.DataFrame()
    dev_df["spatial_block"] = blocks.values
    rows = []
    for block, val_df in dev_df.groupby("spatial_block"):
        train_df = dev_df[dev_df["spatial_block"] != block].copy()
        counts = val_df[inferred.target].value_counts().to_dict()
        if min(counts.get(0, 0), counts.get(1, 0)) < MIN_CLASS_COUNT:
            print(f"\nSpatial block {block} skipped: validation class counts too small {counts}.")
            continue
        print(f"\n================ SPATIAL BLOCK HOLDOUT {block} ================")
        metrics, _ = fit_evaluate_xgb(
            train_df,
            val_df,
            features,
            inferred.target,
            full_params,
            f"spatial_block_{block}",
            {"analysis": "spatial_block_holdout", "spatial_block": block},
        )
        rows.append(metrics)
    return pd.DataFrame(rows)


def run_temporal_robustness(
    df: pd.DataFrame,
    inferred: InferredColumns,
    features: List[str],
    date_series: pd.Series,
    full_params: dict,
) -> pd.DataFrame:
    cutoffs = [pd.Timestamp("2024-10-27"), pd.Timestamp("2025-04-01"), TEMPORAL_CUTOFF]
    rows = []
    for cutoff in cutoffs:
        train_df = df.loc[date_series < cutoff].copy()
        test_df = df.loc[date_series >= cutoff].copy()
        train_counts = train_df[inferred.target].value_counts().to_dict()
        test_counts = test_df[inferred.target].value_counts().to_dict()
        if min(train_counts.get(0, 0), train_counts.get(1, 0), test_counts.get(0, 0), test_counts.get(1, 0)) < MIN_CLASS_COUNT:
            print(f"\nTemporal robustness skipped for {cutoff.date()}: class counts too small.")
            continue
        print(f"\n================ TEMPORAL ROBUSTNESS {cutoff.date()} ================")
        metrics, _ = fit_evaluate_xgb(
            train_df,
            test_df,
            features,
            inferred.target,
            full_params,
            f"temporal_cutoff_{cutoff.date()}",
            {"analysis": "temporal_robustness", "cutoff": str(cutoff.date())},
        )
        rows.append(metrics)
    return pd.DataFrame(rows)


def build_baseline_pipeline(kind: str, params: Optional[dict] = None) -> Pipeline:
    if kind == "GLM logistic regression":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED)
        steps = [
            ("preprocess", FoldPreprocessor(corr_cutoff=CORRELATION_CUTOFF)),
            ("scale", StandardScaler()),
            ("model", clf),
        ]
    elif kind == "GAM spline logistic regression":
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_SEED)
        steps = [
            ("preprocess", FoldPreprocessor(corr_cutoff=CORRELATION_CUTOFF)),
            ("scale", StandardScaler()),
            ("splines", SplineTransformer(n_knots=4, degree=3, include_bias=False)),
            ("model", clf),
        ]
    elif kind == "SVM radial basis classifier":
        base_svm = SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            random_state=RANDOM_SEED,
        )
        clf = CalibratedClassifierCV(base_svm, method="sigmoid", cv=3)
        steps = [
            ("preprocess", FoldPreprocessor(corr_cutoff=CORRELATION_CUTOFF)),
            ("scale", StandardScaler()),
            ("model", clf),
        ]
    elif kind == "BRT gradient boosted trees":
        clf = GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            random_state=RANDOM_SEED,
        )
        steps = [("preprocess", FoldPreprocessor(corr_cutoff=CORRELATION_CUTOFF)), ("model", clf)]
    elif kind == "Random Forest":
        clf = RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=1,
        )
        steps = [("preprocess", FoldPreprocessor(corr_cutoff=CORRELATION_CUTOFF)), ("model", clf)]
    elif kind == "Dummy prevalence":
        clf = DummyClassifier(strategy="prior", random_state=RANDOM_SEED)
        steps = [("preprocess", FoldPreprocessor(corr_cutoff=CORRELATION_CUTOFF)), ("model", clf)]
    elif kind == "XGBoost":
        return build_pipeline(params)
    else:
        raise ValueError(f"Unknown baseline model: {kind}")
    return Pipeline(steps)


def run_baseline_comparison(
    df: pd.DataFrame,
    inferred: InferredColumns,
    features: List[str],
    date_series: pd.Series,
    full_params: dict,
) -> pd.DataFrame:
    train_df = df.loc[date_series < TEMPORAL_CUTOFF].copy()
    test_df = df.loc[date_series >= TEMPORAL_CUTOFF].copy()
    y_train = train_df[inferred.target].astype(int)
    y_test = test_df[inferred.target].astype(int)
    rows = []
    model_order = [
        "Dummy prevalence",
        "GLM logistic regression",
        "GAM spline logistic regression",
        "SVM radial basis classifier",
        "BRT gradient boosted trees",
        "Random Forest",
        "XGBoost",
    ]
    for kind in model_order:
        print(f"\n================ BASELINE COMPARISON: {kind} ================")
        pipe = build_baseline_pipeline(kind, full_params)
        if kind == "XGBoost":
            pipe.set_params(model__scale_pos_weight=scale_pos_weight(y_train))
        pipe.fit(train_df[features], y_train)
        y_prob = pipe.predict_proba(test_df[features])[:, 1]
        metrics = metric_dict(y_test, y_prob)
        metrics.update(
            {
                "analysis": "classifier_comparison",
                "model": kind,
                "feature_set": "Set 4 Full Dynamic Model",
                "n_train": len(train_df),
                "n_test": len(test_df),
            }
        )
        rows.append(metrics)
    return pd.DataFrame(rows)


def run_calibration_analysis(test_predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    plt.figure(figsize=(7, 6))
    for model_name, g in test_predictions.groupby("model"):
        frac_pos, mean_pred = calibration_curve(g["y_true"], g["y_prob"], n_bins=8, strategy="quantile")
        plt.plot(mean_pred, frac_pos, marker="o", label=model_name)
        rows.append(
            {
                "model": model_name,
                "brier_score": brier_score_loss(g["y_true"], g["y_prob"]),
                "mean_predicted_risk": g["y_prob"].mean(),
                "observed_prevalence": g["y_true"].mean(),
            }
        )
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed positive fraction")
    plt.title("Temporal Test Calibration Curves")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "temporal_calibration_curves.png", dpi=300)
    plt.close()
    return pd.DataFrame(rows)


def run_early_warning_ranking(test_predictions: pd.DataFrame) -> pd.DataFrame:
    """Prospective temporal-test ranking: how many outbreaks fall in the top-risk tail."""
    rows = []
    fractions = [0.01, 0.05, 0.10, 0.20]
    for model_name, g in test_predictions.groupby("model"):
        g = g.sort_values("y_prob", ascending=False).reset_index(drop=True)
        total_positive = int(g["y_true"].sum())
        for fraction in fractions:
            n_flagged = max(1, int(np.ceil(len(g) * fraction)))
            top = g.head(n_flagged)
            positives_found = int(top["y_true"].sum())
            rows.append(
                {
                    "model": model_name,
                    "risk_tier": f"Top {int(fraction * 100)}% predicted risk",
                    "risk_fraction": fraction,
                    "n_flagged": n_flagged,
                    "positives_found": positives_found,
                    "total_positives": total_positive,
                    "recall_at_risk_tier": positives_found / total_positive if total_positive else np.nan,
                    "precision_at_risk_tier": positives_found / n_flagged if n_flagged else np.nan,
                    "mean_predicted_risk": top["y_prob"].mean(),
                }
            )
    return pd.DataFrame(rows)


def plot_early_warning_ranking(ranking_df: pd.DataFrame) -> None:
    if ranking_df.empty:
        return
    plt.figure(figsize=(11, 6))
    sns.lineplot(
        data=ranking_df,
        x="risk_fraction",
        y="recall_at_risk_tier",
        hue="model",
        marker="o",
    )
    plt.xlabel("Share of temporal-test locations flagged as high risk")
    plt.ylabel("Outbreak recall captured in flagged tier")
    plt.ylim(0, 1)
    plt.title("Early-Warning Ranking: Outbreak Capture in Top Predicted-Risk Tiers")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "early_warning_top_risk_recall.png", dpi=300)
    plt.close()


def run_permutation_importance_analysis(
    model: Pipeline,
    test_df: pd.DataFrame,
    features: List[str],
    target: str,
) -> pd.DataFrame:
    y_test = test_df[target].astype(int)
    scoring = "average_precision" if y_test.nunique() == 2 else "accuracy"
    result = permutation_importance(
        model,
        test_df[features],
        y_test,
        n_repeats=5,
        random_state=RANDOM_SEED,
        scoring=scoring,
        n_jobs=1,
    )
    importance_df = pd.DataFrame(
        {
            "feature": features,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
            "feature_group": [group_for_feature(f) for f in features],
            "scoring": scoring,
        }
    ).sort_values("importance_mean", ascending=False)

    top = importance_df.head(25)
    plt.figure(figsize=(8, max(5, len(top) * 0.28)))
    sns.barplot(data=top, y="feature", x="importance_mean", color="#8a5a2b")
    plt.xlabel("Mean decrease in temporal-test PR-AUC")
    plt.ylabel("Predictor")
    plt.title("Permutation Importance: Full Dynamic XGBoost Model")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "permutation_importance_full_dynamic_xgboost.png", dpi=300)
    plt.close()

    grouped = (
        importance_df.groupby("feature_group", as_index=False)["importance_mean"]
        .sum()
        .sort_values("importance_mean", ascending=False)
    )
    plt.figure(figsize=(9, 6))
    sns.barplot(data=grouped, y="feature_group", x="importance_mean", color="#6f7f3f")
    plt.xlabel("Summed mean decrease in temporal-test PR-AUC")
    plt.ylabel("Predictor group")
    plt.title("Grouped Permutation Importance: Full Dynamic XGBoost Model")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "grouped_permutation_importance_full_dynamic_xgboost.png", dpi=300)
    plt.close()
    return importance_df


def classify_error(row: pd.Series) -> str:
    if row["y_true"] == 1 and row["y_pred"] == 1:
        return "True positive"
    if row["y_true"] == 0 and row["y_pred"] == 0:
        return "True negative"
    if row["y_true"] == 0 and row["y_pred"] == 1:
        return "False positive"
    return "False negative"


def run_spatial_error_analysis(test_predictions: pd.DataFrame, coords: List[str]) -> pd.DataFrame:
    lon_col = next((c for c in coords if c.lower() in {"longitude", "lon", "x"}), None)
    lat_col = next((c for c in coords if c.lower() in {"latitude", "lat", "y"}), None)
    if not lon_col or not lat_col:
        print("\nSpatial error analysis skipped: coordinate columns unavailable.")
        return pd.DataFrame()

    g = test_predictions[test_predictions["model"] == "Set 4 Full Dynamic Model"].copy()
    if g.empty:
        return pd.DataFrame()
    g["error_type"] = g.apply(classify_error, axis=1)
    summary = g.groupby("error_type", as_index=False).agg(
        n=("error_type", "size"),
        mean_predicted_risk=("y_prob", "mean"),
        mean_longitude=(lon_col, "mean"),
        mean_latitude=(lat_col, "mean"),
    )

    palette = {
        "True positive": "#1b9e77",
        "True negative": "#8f8f8f",
        "False positive": "#d95f02",
        "False negative": "#7570b3",
    }
    plt.figure(figsize=(8, 7))
    sns.scatterplot(
        data=g,
        x=lon_col,
        y=lat_col,
        hue="error_type",
        palette=palette,
        s=35,
        alpha=0.85,
    )
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Spatial Distribution of Prediction Errors: Full Dynamic XGBoost")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "spatial_prediction_error_map_full_dynamic_xgboost.png", dpi=300)
    plt.close()
    return summary


def run_hotspot_detection(test_predictions: pd.DataFrame, coords: List[str]) -> pd.DataFrame:
    lon_col = next((c for c in coords if c.lower() in {"longitude", "lon", "x"}), None)
    lat_col = next((c for c in coords if c.lower() in {"latitude", "lat", "y"}), None)
    if not lon_col or not lat_col:
        print("\nHotspot detection skipped: coordinate columns unavailable.")
        return pd.DataFrame()

    g = test_predictions[test_predictions["model"] == "Set 4 Full Dynamic Model"].copy()
    if g.empty:
        return pd.DataFrame()
    threshold = g["y_prob"].quantile(0.90)
    high = g[g["y_prob"] >= threshold].copy()
    if len(high) < 3:
        print("\nHotspot detection skipped: fewer than three high-risk temporal-test locations.")
        return pd.DataFrame()

    xy = high[[lon_col, lat_col]].to_numpy()
    xy_std = xy.std(axis=0)
    xy_std[xy_std == 0] = 1
    xy_scaled = (xy - xy.mean(axis=0)) / xy_std
    clusters = DBSCAN(eps=0.65, min_samples=3).fit_predict(xy_scaled)
    high["hotspot_cluster"] = clusters
    clustered = high[high["hotspot_cluster"] >= 0]
    summary = (
        clustered.groupby("hotspot_cluster", as_index=False)
        .agg(
            n_locations=("hotspot_cluster", "size"),
            observed_outbreaks=("y_true", "sum"),
            mean_predicted_risk=("y_prob", "mean"),
            centroid_longitude=(lon_col, "mean"),
            centroid_latitude=(lat_col, "mean"),
        )
        .sort_values(["observed_outbreaks", "mean_predicted_risk"], ascending=False)
    )

    plt.figure(figsize=(8, 7))
    plt.scatter(g[lon_col], g[lat_col], c="#d0d0d0", s=18, alpha=0.45, label="Temporal-test locations")
    if not clustered.empty:
        sns.scatterplot(
            data=clustered,
            x=lon_col,
            y=lat_col,
            hue="hotspot_cluster",
            palette="tab10",
            s=55,
            alpha=0.95,
        )
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Predicted High-Risk Hotspot Clusters: Full Dynamic XGBoost")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "predicted_high_risk_hotspot_clusters.png", dpi=300)
    plt.close()
    return summary


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()


def plot_temporal_metrics(metrics_df: pd.DataFrame) -> None:
    order = metrics_df["model"].tolist()
    auc_long = metrics_df.melt(id_vars="model", value_vars=["roc_auc", "pr_auc"], var_name="metric", value_name="score")
    plt.figure(figsize=(10, 6))
    sns.barplot(data=auc_long, x="model", y="score", hue="metric", order=order)
    plt.xticks(rotation=25, ha="right")
    plt.ylim(0, 1)
    plt.title("Temporal Test ROC-AUC and PR-AUC by Feature Set")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "temporal_auc_comparison.png", dpi=300)
    plt.close()

    class_long = metrics_df.melt(
        id_vars="model", value_vars=["precision", "recall", "f1"], var_name="metric", value_name="score"
    )
    plt.figure(figsize=(10, 6))
    sns.barplot(data=class_long, x="model", y="score", hue="metric", order=order)
    plt.xticks(rotation=25, ha="right")
    plt.ylim(0, 1)
    plt.title("Temporal Test Classification Metrics by Feature Set")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "temporal_classification_metrics.png", dpi=300)
    plt.close()

    gains = metrics_df[["model", "roc_auc", "pr_auc", "f1"]].copy()
    for metric in ["roc_auc", "pr_auc", "f1"]:
        gains[f"{metric}_gain_vs_previous"] = gains[metric].diff()
    gain_long = gains.melt(
        id_vars="model",
        value_vars=["roc_auc_gain_vs_previous", "pr_auc_gain_vs_previous", "f1_gain_vs_previous"],
        var_name="metric",
        value_name="gain",
    )
    plt.figure(figsize=(10, 6))
    sns.barplot(data=gain_long.dropna(), x="model", y="gain", hue="metric")
    plt.axhline(0, color="black", linewidth=1)
    plt.xticks(rotation=25, ha="right")
    plt.title("Incremental Performance Gain on Temporal Test Set")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "incremental_performance_gain.png", dpi=300)
    plt.close()


def plot_curves(pred_df: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 6))
    for model_name, g in pred_df.groupby("model"):
        if g["y_true"].nunique() == 2:
            fpr, tpr, _ = roc_curve(g["y_true"], g["y_prob"])
            auc = roc_auc_score(g["y_true"], g["y_prob"])
            plt.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves on Temporal Test Set")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "temporal_roc_curves.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 6))
    for model_name, g in pred_df.groupby("model"):
        precision, recall, _ = precision_recall_curve(g["y_true"], g["y_prob"])
        ap = average_precision_score(g["y_true"], g["y_prob"])
        plt.plot(recall, precision, label=f"{model_name} (AP={ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves on Temporal Test Set")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "temporal_precision_recall_curves.png", dpi=300)
    plt.close()


def plot_confusion_matrices(metrics_df: pd.DataFrame) -> None:
    for _, row in metrics_df.iterrows():
        cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt=".0f", cmap="Blues", xticklabels=[0, 1], yticklabels=[0, 1])
        plt.xlabel("Predicted")
        plt.ylabel("Observed")
        plt.title(f"Confusion Matrix: {row['model']}")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"confusion_matrix_{safe_name(row['model'])}.png", dpi=300)
        plt.close()


def plot_importance(importance_df: pd.DataFrame) -> None:
    for model_name, g in importance_df.groupby("model"):
        top = g.sort_values("importance", ascending=False).head(25)
        plt.figure(figsize=(8, max(5, len(top) * 0.25)))
        sns.barplot(data=top, y="feature", x="importance", color="#3b6ea8")
        plt.title(f"XGBoost Feature Importance: {model_name}")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"feature_importance_{safe_name(model_name)}.png", dpi=300)
        plt.close()


def group_for_feature(feature: str) -> str:
    for group, patterns in GROUP_PATTERNS.items():
        if any(re.search(pattern, feature) for pattern in patterns):
            return group
    return "Other"


def plot_grouped_importance(importance_df: pd.DataFrame) -> pd.DataFrame:
    set4 = importance_df[importance_df["model"] == "Set 4 Full Dynamic Model"].copy()
    set4["group"] = set4["feature"].map(group_for_feature)
    grouped = set4.groupby("group", as_index=False)["importance"].sum().sort_values("importance", ascending=False)
    plt.figure(figsize=(9, 6))
    sns.barplot(data=grouped, y="group", x="importance", color="#4c7f5d")
    plt.title("Grouped Feature Importance: Set 4 Full Dynamic Model")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "grouped_feature_importance_set4.png", dpi=300)
    plt.close()
    return grouped


def plot_province_holdout(metrics_df: pd.DataFrame) -> None:
    if metrics_df.empty:
        return
    long = metrics_df.melt(
        id_vars=["province", "model"], value_vars=["roc_auc", "pr_auc", "f1"], var_name="metric", value_name="score"
    )
    plt.figure(figsize=(12, 7))
    sns.catplot(data=long, x="province", y="score", hue="model", col="metric", kind="bar", height=4, aspect=1.1)
    plt.ylim(0, 1)
    plt.savefig(PLOTS_DIR / "province_holdout_performance.png", dpi=300, bbox_inches="tight")
    plt.close("all")


def plot_supplementary_metric_bars(df: pd.DataFrame, id_col: str, filename: str, title: str) -> None:
    if df.empty:
        return
    metrics = [m for m in ["roc_auc", "pr_auc", "f1"] if m in df.columns]
    long = df.melt(id_vars=id_col, value_vars=metrics, var_name="metric", value_name="score")
    plt.figure(figsize=(10, 6))
    sns.barplot(data=long, x=id_col, y="score", hue="metric")
    plt.xticks(rotation=30, ha="right")
    plt.ylim(0, 1)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=300)
    plt.close()


def plot_holdout_summary(df: pd.DataFrame, filename: str, title: str) -> None:
    if df.empty:
        return
    summary = df.groupby("analysis", as_index=False)[["roc_auc", "pr_auc", "f1"]].mean()
    long = summary.melt(id_vars="analysis", value_vars=["roc_auc", "pr_auc", "f1"], var_name="metric", value_name="score")
    plt.figure(figsize=(8, 5))
    sns.barplot(data=long, x="analysis", y="score", hue="metric")
    plt.xticks(rotation=20, ha="right")
    plt.ylim(0, 1)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=300)
    plt.close()


def write_outputs(
    temporal_metrics: pd.DataFrame,
    province_metrics: pd.DataFrame,
    selected_features: pd.DataFrame,
    test_predictions: pd.DataFrame,
    province_predictions: pd.DataFrame,
    grouped_importance: pd.DataFrame,
    ablation_metrics: pd.DataFrame,
    ablation_predictions: pd.DataFrame,
    cell_holdout_metrics: pd.DataFrame,
    spatial_holdout_metrics: pd.DataFrame,
    temporal_robustness_metrics: pd.DataFrame,
    baseline_metrics: pd.DataFrame,
    calibration_metrics: pd.DataFrame,
    early_warning_metrics: pd.DataFrame,
    permutation_importance_metrics: pd.DataFrame,
    spatial_error_metrics: pd.DataFrame,
    hotspot_metrics: pd.DataFrame,
) -> None:
    temporal_metrics.to_csv(RESULTS_DIR / "model_comparison_metrics_temporal_test.csv", index=False)
    province_metrics.to_csv(RESULTS_DIR / "province_holdout_metrics.csv", index=False)
    selected_features.to_csv(RESULTS_DIR / "selected_features_by_model.csv", index=False)
    test_predictions.to_csv(RESULTS_DIR / "test_predictions_by_model.csv", index=False)
    province_predictions.to_csv(RESULTS_DIR / "province_holdout_predictions.csv", index=False)
    grouped_importance.to_csv(RESULTS_DIR / "grouped_feature_importance_set4.csv", index=False)
    ablation_metrics.to_csv(RESULTS_DIR / "group_ablation_metrics.csv", index=False)
    ablation_predictions.to_csv(RESULTS_DIR / "group_ablation_predictions.csv", index=False)
    cell_holdout_metrics.to_csv(RESULTS_DIR / "cell_id_holdout_metrics.csv", index=False)
    spatial_holdout_metrics.to_csv(RESULTS_DIR / "spatial_block_holdout_metrics.csv", index=False)
    temporal_robustness_metrics.to_csv(RESULTS_DIR / "temporal_robustness_metrics.csv", index=False)
    baseline_metrics.to_csv(RESULTS_DIR / "baseline_model_comparison_metrics.csv", index=False)
    calibration_metrics.to_csv(RESULTS_DIR / "calibration_metrics_temporal_test.csv", index=False)
    early_warning_metrics.to_csv(RESULTS_DIR / "early_warning_top_risk_ranking_metrics.csv", index=False)
    permutation_importance_metrics.to_csv(
        RESULTS_DIR / "permutation_importance_full_dynamic_xgboost.csv", index=False
    )
    spatial_error_metrics.to_csv(RESULTS_DIR / "spatial_error_summary_full_dynamic_xgboost.csv", index=False)
    hotspot_metrics.to_csv(RESULTS_DIR / "predicted_high_risk_hotspot_clusters.csv", index=False)


def print_interpretation(temporal_metrics: pd.DataFrame, province_metrics: pd.DataFrame, grouped: pd.DataFrame) -> None:
    print("\n================ FINAL INTERPRETATION ================")
    by_model = temporal_metrics.set_index("model")
    s1 = "Set 1 Static Baseline"
    s2 = "Set 2 Static + Weather"
    s3 = "Set 3 Static + Weather + Dynamic Satellite"
    s4 = "Set 4 Full Dynamic Model"

    def delta(metric: str, a: str, b: str) -> float:
        return float(by_model.loc[b, metric] - by_model.loc[a, metric])

    print(
        f"1. Weather vs static: PR-AUC change {delta('pr_auc', s1, s2):+.3f}, "
        f"ROC-AUC change {delta('roc_auc', s1, s2):+.3f}."
    )
    print(
        f"2. Dynamic satellite vs static + weather: PR-AUC change {delta('pr_auc', s2, s3):+.3f}, "
        f"ROC-AUC change {delta('roc_auc', s2, s3):+.3f}."
    )
    print(
        f"3. Epidemiological pressure in full model: PR-AUC change {delta('pr_auc', s3, s4):+.3f}, "
        f"ROC-AUC change {delta('roc_auc', s3, s4):+.3f}."
    )
    top_groups = grouped.head(5)
    print("4. Top Set 4 feature groups by summed XGBoost importance:")
    for _, row in top_groups.iterrows():
        print(f"   {row['group']}: {row['importance']:.4f}")
    if not province_metrics.empty:
        temporal_f1 = float(by_model.loc[s4, "f1"])
        province_f1 = province_metrics[province_metrics["model"] == s4]["f1"].mean()
        print(
            f"5. Province holdout Set 4 mean F1 was {province_f1:.3f} versus temporal-test F1 "
            f"{temporal_f1:.3f}; larger drops indicate weaker geographic transferability."
        )
    else:
        print("5. Province holdout was not available or all folds were skipped.")


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    ensure_output_dirs()
    data_path = find_data_path()
    df = pd.read_csv(data_path)

    target, binary_candidates = infer_target(df)
    if target is None:
        print("Binary target column is unclear. Candidate binary columns:")
        for col in binary_candidates:
            print(f"  {col}: {df[col].value_counts(dropna=False).to_dict()}")
        return

    date_col = infer_date_column(df)
    date_series = pd.to_datetime(df[date_col], errors="coerce")
    coords = infer_coordinate_columns(df)
    df, province_col, province_derived = infer_or_derive_province(df, coords)
    inferred = InferredColumns(target, date_col, province_col, coords, province_derived)

    print_inspection(df, inferred, date_series)
    if date_series.isna().any():
        raise ValueError("Date parsing failed for at least one row.")

    feature_sets = select_feature_sets(df, inferred)
    for name, features in feature_sets.items():
        if not features:
            raise ValueError(f"No features selected for {name}.")

    temporal_metrics, selected_features, test_predictions, models, importance_df = run_temporal_models(
        df, inferred, feature_sets, date_series
    )
    province_metrics, province_predictions = run_province_holdout(
        df, inferred, feature_sets, date_series, temporal_metrics
    )
    full_model_name = "Set 4 Full Dynamic Model"
    full_features = feature_sets[full_model_name]
    full_params = json.loads(
        temporal_metrics.loc[temporal_metrics["model"] == full_model_name, "best_params"].iloc[0]
    )

    ablation_metrics, ablation_predictions = run_group_ablation(
        df, inferred, full_features, date_series, full_params
    )
    cell_holdout_metrics = run_cell_holdout(df, inferred, full_features, date_series, full_params)
    spatial_holdout_metrics = run_spatial_block_holdout(df, inferred, full_features, date_series, full_params)
    temporal_robustness_metrics = run_temporal_robustness(df, inferred, full_features, date_series, full_params)
    baseline_metrics = run_baseline_comparison(df, inferred, full_features, date_series, full_params)
    calibration_metrics = run_calibration_analysis(test_predictions)
    early_warning_metrics = run_early_warning_ranking(test_predictions)
    test_df = df.loc[date_series >= TEMPORAL_CUTOFF].copy()
    permutation_importance_metrics = run_permutation_importance_analysis(
        models[full_model_name], test_df, full_features, inferred.target
    )
    spatial_error_metrics = run_spatial_error_analysis(test_predictions, inferred.coordinates)
    hotspot_metrics = run_hotspot_detection(test_predictions, inferred.coordinates)

    plot_temporal_metrics(temporal_metrics)
    plot_curves(test_predictions)
    plot_confusion_matrices(temporal_metrics)
    plot_importance(importance_df)
    plot_province_holdout(province_metrics)
    grouped_importance = plot_grouped_importance(importance_df)
    plot_supplementary_metric_bars(
        ablation_metrics,
        "experiment",
        "group_ablation_performance.png",
        "Set 4 Feature-Group Ablation on Temporal Test Set",
    )
    plot_supplementary_metric_bars(
        temporal_robustness_metrics,
        "cutoff",
        "temporal_robustness_performance.png",
        "Temporal Robustness Across Cutoff Dates",
    )
    plot_supplementary_metric_bars(
        baseline_metrics,
        "model",
        "baseline_model_comparison.png",
        "Classifier Comparison on Temporal Test Set: XGBoost vs GLM, GAM, SVM, BRT, and Random Forest",
    )
    plot_early_warning_ranking(early_warning_metrics)
    holdout_metrics = pd.concat(
        [
            cell_holdout_metrics.assign(analysis="cell_id_holdout") if not cell_holdout_metrics.empty else cell_holdout_metrics,
            spatial_holdout_metrics.assign(analysis="spatial_block_holdout")
            if not spatial_holdout_metrics.empty
            else spatial_holdout_metrics,
        ],
        ignore_index=True,
    )
    plot_holdout_summary(
        holdout_metrics,
        "cell_and_spatial_holdout_summary.png",
        "Mean Development-Period Spatial Generalization Performance",
    )

    write_outputs(
        temporal_metrics,
        province_metrics,
        selected_features,
        test_predictions,
        province_predictions,
        grouped_importance,
        ablation_metrics,
        ablation_predictions,
        cell_holdout_metrics,
        spatial_holdout_metrics,
        temporal_robustness_metrics,
        baseline_metrics,
        calibration_metrics,
        early_warning_metrics,
        permutation_importance_metrics,
        spatial_error_metrics,
        hotspot_metrics,
    )

    print("\nTemporal test metrics:")
    print(temporal_metrics.to_string(index=False))
    if not province_metrics.empty:
        print("\nProvince holdout metrics:")
        print(province_metrics.to_string(index=False))
    print("\nSupplementary ICDM experiment outputs:")
    print(f"  Group ablation rows: {len(ablation_metrics)}")
    print(f"  Cell-id holdout folds: {len(cell_holdout_metrics)}")
    print(f"  Spatial block holdouts: {len(spatial_holdout_metrics)}")
    print(f"  Temporal robustness cutoffs: {len(temporal_robustness_metrics)}")
    print(f"  Baseline models: {len(baseline_metrics)}")
    print(f"  Calibration rows: {len(calibration_metrics)}")
    print(f"  Early-warning ranking rows: {len(early_warning_metrics)}")
    print(f"  Permutation-importance rows: {len(permutation_importance_metrics)}")
    print(f"  Spatial error summary rows: {len(spatial_error_metrics)}")
    print(f"  Predicted hotspot clusters: {len(hotspot_metrics)}")
    print_interpretation(temporal_metrics, province_metrics, grouped_importance)
    print(f"\nOutputs saved under: {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
