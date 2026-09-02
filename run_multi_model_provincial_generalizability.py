"""
Multi-Model Leave-One-Province-Out (LOPO) Spatial Generalizability Benchmark
=============================================================================
Evaluates all 5 model architectures:
  1. Tuned XGBoost (Baseline)
  2. TabM (Deep Tabular Neural Net via PyTorch)
  3. Bagging PU Learning (Positive-Unlabeled)
  4. LightGBM (Gradient Boosted Trees)
  5. Random Forest (Balanced Ensemble)

Across all Canadian jurisdictions:
  - British Columbia (158 cases, 403 controls)
  - Alberta (112 cases, 351 controls)
  - Saskatchewan (60 cases, 191 controls)
  - Ontario (62 cases, 209 controls)
  - Quebec (57 cases, 174 controls)
  - Manitoba & Atlantic (45 cases, 154 controls)
"""

from __future__ import annotations
import os
import sys
import logging
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, brier_score_loss, roc_curve
import xgboost as xgb
import lightgbm as lgb
import torch

from benchmark_5models_spatial_cv import TunedXGBoostModelWrapper, TabMClassifierWrapper, BaggingPULearningClassifier
from generate_all_model_risk_maps import (
    FoldPreprocessor,
    load_canada_provinces
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")

# Aesthetics
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#495057"
plt.rcParams["axes.linewidth"] = 1.0


def assign_provinces_to_data(df: pd.DataFrame, prov_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    pts = gpd.GeoDataFrame(
        df[["cell_id", "longitude", "latitude", "status"]],
        geometry=gpd.points_from_xy(df.longitude, df.latitude),
        crs="EPSG:4326"
    ).to_crs(epsg=3978)
    joined = gpd.sjoin(pts, prov_gdf[["name", "geometry"]], how="left", predicate="within")
    
    province_map = {
        "British Columbia": "British Columbia",
        "Alberta": "Alberta",
        "Saskatchewan": "Saskatchewan",
        "Ontario": "Ontario",
        "Quebec": "Quebec",
        "Manitoba": "Manitoba & Atlantic",
        "Nova Scotia": "Manitoba & Atlantic",
        "New Brunswick": "Manitoba & Atlantic",
        "Newfoundland and Labrador": "Manitoba & Atlantic",
        "Prince Edward Island": "Manitoba & Atlantic"
    }
    
    df_out = df.copy()
    df_out["province"] = joined["name"].map(province_map).fillna("Manitoba & Atlantic")
    return df_out


def run_multi_model_lopo_benchmark(
    df_prov: pd.DataFrame,
    all_features: List[str]
) -> pd.DataFrame:
    target_col = "status"
    provinces = ["British Columbia", "Alberta", "Saskatchewan", "Ontario", "Quebec", "Manitoba & Atlantic"]
    
    model_names = [
        "Tuned XGBoost (Baseline)",
        "TabM (Deep Tabular Neural Net)",
        "Bagging PU Learning",
        "LightGBM",
        "Random Forest (Balanced)"
    ]

    results = []

    for held_out_prov in provinces:
        logging.info(f"\n=======================================================")
        logging.info(f"LOPO Spatial Fold: Held-out Province = {held_out_prov}")
        logging.info(f"=======================================================")

        train_mask = df_prov["province"] != held_out_prov
        test_mask = df_prov["province"] == held_out_prov

        df_tr = df_prov[train_mask]
        df_te = df_prov[test_mask]

        X_tr = df_tr[all_features]
        y_tr = df_tr[target_col].values
        X_te = df_te[all_features]
        y_te = df_te[target_col].values

        n_cases = int(np.sum(y_te))
        n_controls = int(len(y_te) - n_cases)

        prep = FoldPreprocessor(nzv_threshold=0.95, correlation_threshold=0.90)
        X_tr_proc = prep.fit_transform(X_tr)
        X_te_proc = prep.transform(X_te)

        pos_w = (len(y_tr) - np.sum(y_tr)) / np.sum(y_tr)

        # Instantiate all 5 models
        models = {
            "Tuned XGBoost (Baseline)": TunedXGBoostModelWrapper(
                n_trials=15, random_state=42
            ),
            "TabM (Deep Tabular Neural Net)": TabMClassifierWrapper(
                n_trials=5, random_state=42
            ),
            "Bagging PU Learning": BaggingPULearningClassifier(
                random_state=42
            ),
            "LightGBM": lgb.LGBMClassifier(
                n_estimators=150, max_depth=5, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=pos_w, random_state=42, n_jobs=-1, verbose=-1
            ),
            "Random Forest (Balanced)": RandomForestClassifier(
                n_estimators=200, max_depth=12, class_weight="balanced",
                random_state=42, n_jobs=-1
            )
        }

        for m_name, model in models.items():
            logging.info(f"  Training model: {m_name} for held-out {held_out_prov}...")
            model.fit(X_tr_proc, y_tr)
            probs = model.predict_proba(X_te_proc)[:, 1]

            roc = roc_auc_score(y_te, probs)
            prec, rec, _ = precision_recall_curve(y_te, probs)
            pr_auc = auc(rec, prec)
            brier = brier_score_loss(y_te, probs)

            fpr, tpr, _ = roc_curve(y_te, probs)
            idx_90 = np.where(fpr <= 0.10)[0]
            sens_at_90_spec = tpr[idx_90[-1]] if len(idx_90) > 0 else 0.0

            sorted_idx = np.argsort(probs)[::-1]
            sorted_y = y_te[sorted_idx]
            k_10 = max(1, int(len(sorted_y) * 0.10))
            capture_10 = np.sum(sorted_y[:k_10]) / np.sum(sorted_y) * 100

            results.append({
                "Target_Province": held_out_prov,
                "Model": m_name,
                "Test_Cases": n_cases,
                "Test_Controls": n_controls,
                "Spatial_ROC_AUC": roc,
                "Spatial_PR_AUC": pr_auc,
                "Sensitivity_at_90pct_Spec": sens_at_90_spec,
                "Brier_Score": brier,
                "Top10_Territory_Capture_Pct": capture_10
            })

    return pd.DataFrame(results)


# ==============================================================================
# VISUALIZATION SUITE
# ==============================================================================

def plot_multi_model_provincial_figures(df_metrics: pd.DataFrame, output_dir: str):
    provinces = ["British Columbia", "Alberta", "Saskatchewan", "Ontario", "Quebec", "Manitoba & Atlantic"]
    models = [
        "Tuned XGBoost (Baseline)",
        "TabM (Deep Tabular Neural Net)",
        "Bagging PU Learning",
        "LightGBM",
        "Random Forest (Balanced)"
    ]
    model_colors = ["#2b5c8f", "#d95f02", "#1b9e77", "#7570b3", "#e7298a"]

    # --------------------------------------------------------------------------
    # Figure 1: Spatial PR-AUC & ROC-AUC Grouped Bars
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7.5), dpi=300)
    
    n_provs = len(provinces)
    n_models = len(models)
    bar_width = 0.15
    y_indices = np.arange(n_provs)

    for i, (m_name, color) in enumerate(zip(models, model_colors)):
        sub_df = df_metrics[df_metrics["Model"] == m_name].set_index("Target_Province").reindex(provinces)
        offset = (i - n_models / 2 + 0.5) * bar_width
        
        # Panel 1: PR-AUC
        ax1.barh(y_indices + offset, sub_df["Spatial_PR_AUC"], height=bar_width, label=m_name, color=color, edgecolor="#212529", alpha=0.88)
        
        # Panel 2: ROC-AUC
        ax2.barh(y_indices + offset, sub_df["Spatial_ROC_AUC"], height=bar_width, label=m_name, color=color, edgecolor="#212529", alpha=0.88)

    # Styling Panel 1
    ax1.set_yticks(y_indices)
    prov_labels = [f"{p}\n(N={df_metrics[df_metrics['Target_Province']==p]['Test_Cases'].iloc[0] + df_metrics[df_metrics['Target_Province']==p]['Test_Controls'].iloc[0]})" for p in provinces]
    ax1.set_yticklabels(prov_labels, fontweight="bold", fontsize=9.5)
    ax1.set_xlabel("Spatial PR-AUC (Precision-Recall AUC)", fontsize=11, fontweight="bold")
    ax1.set_title("A. Cross-Provincial PR-AUC Across 5 Model Architectures", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlim([0.70, 1.02])
    ax1.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax1.invert_yaxis()
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="white")

    # Styling Panel 2
    ax2.set_yticks(y_indices)
    ax2.set_yticklabels(provinces, fontweight="bold", fontsize=9.5)
    ax2.set_xlabel("Spatial ROC-AUC", fontsize=11, fontweight="bold")
    ax2.set_title("B. Cross-Provincial ROC-AUC Across 5 Model Architectures", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlim([0.85, 1.01])
    ax2.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax2.invert_yaxis()

    plt.suptitle("Leave-One-Province-Out (LOPO) Spatial Generalizability Benchmark Across 5 Architectures", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_bar_path = os.path.join(output_dir, "multi_model_provincial_prauc_roc_comparison.png")
    plt.savefig(save_bar_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved Multi-Model Provincial PR/ROC Comparison to: {save_bar_path}")

    # --------------------------------------------------------------------------
    # Figure 2: Brier Score Calibration & Sensitivity Comparison
    # --------------------------------------------------------------------------
    fig, (ax3, ax4) = plt.subplots(1, 2, figsize=(18, 7.5), dpi=300)

    for i, (m_name, color) in enumerate(zip(models, model_colors)):
        sub_df = df_metrics[df_metrics["Model"] == m_name].set_index("Target_Province").reindex(provinces)
        offset = (i - n_models / 2 + 0.5) * bar_width
        
        # Panel 3: Brier Score
        ax3.barh(y_indices + offset, sub_df["Brier_Score"], height=bar_width, label=m_name, color=color, edgecolor="#212529", alpha=0.88)
        
        # Panel 4: Sensitivity @ 90% Specificity
        ax4.barh(y_indices + offset, sub_df["Sensitivity_at_90pct_Spec"] * 100, height=bar_width, label=m_name, color=color, edgecolor="#212529", alpha=0.88)

    ax3.set_yticks(y_indices)
    ax3.set_yticklabels(prov_labels, fontweight="bold", fontsize=9.5)
    ax3.set_xlabel("Brier Calibration Score (Lower is Better)", fontsize=11, fontweight="bold")
    ax3.set_title("A. Cross-Provincial Calibration Error (Brier Score)", fontsize=12, fontweight="bold", pad=10)
    ax3.set_xlim([0.0, 0.16])
    ax3.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax3.invert_yaxis()
    ax3.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")

    ax4.set_yticks(y_indices)
    ax4.set_yticklabels(provinces, fontweight="bold", fontsize=9.5)
    ax4.set_xlabel("Sensitivity (%) @ Fixed 90% Specificity", fontsize=11, fontweight="bold")
    ax4.set_title("B. Out-of-Province Outbreak Sensitivity @ 90% Specificity", fontsize=12, fontweight="bold", pad=10)
    ax4.set_xlim([0, 105])
    ax4.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax4.invert_yaxis()

    plt.suptitle("Probability Calibration and Outbreak Sensitivity Across Canadian Jurisdictions", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_calib_path = os.path.join(output_dir, "multi_model_provincial_brier_sensitivity_comparison.png")
    plt.savefig(save_calib_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved Multi-Model Provincial Brier/Sensitivity Comparison to: {save_calib_path}")


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    output_dir = "benchmark_results/provincial_5models"
    os.makedirs(output_dir, exist_ok=True)

    train_path = "data/Final_Geospatial_Modeling_Data_with_Coords.csv"
    logging.info("Loading training data and Canadian provinces...")
    df_train = pd.read_csv(train_path)
    prov_gdf = load_canada_provinces()

    df_prov = assign_provinces_to_data(df_train, prov_gdf)
    logging.info(f"Provincial distribution:\n{df_prov.groupby(['province', 'status']).size()}")

    meta_cols = ["cell_id", "date", "status", "longitude", "latitude", "province"]
    all_features = [c for c in df_train.columns if c not in meta_cols]

    logging.info(f"Starting Multi-Model LOPO Benchmark for {len(all_features)} features across 5 models...")
    df_metrics = run_multi_model_lopo_benchmark(df_prov, all_features)

    csv_path = os.path.join(output_dir, "multi_model_provincial_metrics_summary.csv")
    df_metrics.to_csv(csv_path, index=False)
    df_metrics.to_csv(os.path.join(output_dir, "Supplementary_Table_S1_LOPO.csv"), index=False)

    plot_multi_model_provincial_figures(df_metrics, output_dir)
    logging.info("=== Multi-Model Leave-One-Province-Out Benchmark Completed Successfully! ===")


if __name__ == "__main__":
    main()
