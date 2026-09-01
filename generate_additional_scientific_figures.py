"""
Additional High-Impact Scientific Figures for HPAI Risk Modeling Manuscript
===========================================================================
Generates 5 publication-grade figures:
  1. Figure A: Calibration Reliability Curves & Brier Score Comparison (`calibration_reliability_curves.png`)
  2. Figure B: SHAP Feature Attribution & Domain-Level Contribution (`shap_feature_importance_breakdown.png`)
  3. Figure C: 5-Fold Spatial Block Cross-Validation Map (`spatial_cv_blocks_canada_map.png`)
  4. Figure D: Epidemiological Surveillance Capture / Cumulative Gain Curve (`surveillance_cumulative_gain_curve.png`)
  5. Figure E: Multi-Model Spatial Risk Consensus & Epistemic Uncertainty Map (`multi_model_spatial_uncertainty_map.png`)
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
from matplotlib.colors import Normalize
from shapely.geometry import box
import seaborn as sns
from matplotlib_scalebar.scalebar import ScaleBar

from sklearn.cluster import KMeans
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
import shap

from generate_all_model_risk_maps import (
    FoldPreprocessor,
    TabMClassifierWrapper,
    BaggingPULearningClassifier,
    load_canada_provinces
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")

# Global style settings
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#495057"
plt.rcParams["axes.linewidth"] = 1.0


# ==============================================================================
# FIGURE A: CALIBRATION RELIABILITY DIAGRAMS
# ==============================================================================

def generate_calibration_curves(
    cv_y_true: Dict[str, List[np.ndarray]],
    cv_y_prob: Dict[str, List[np.ndarray]],
    save_path: str
):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
    
    colors = {
        "Random Forest (Balanced)": "#2b5c8f",
        "LightGBM": "#2ca02c",
        "Tuned XGBoost (Baseline)": "#d95f02",
        "TabM (Deep Tabular)": "#7570b3",
        "Bagging PU Learning": "#e7298a"
    }

    ax1.plot([0, 1], [0, 1], "k--", label="Perfect Calibration (Ideal)", lw=1.8, alpha=0.8)
    
    brier_scores = {}

    for model_name in cv_y_prob.keys():
        all_y = np.concatenate(cv_y_true[model_name])
        all_p = np.concatenate(cv_y_prob[model_name])
        
        prob_true, prob_pred = calibration_curve(all_y, all_p, n_bins=10, strategy="quantile")
        brier = brier_score_loss(all_y, all_p)
        brier_scores[model_name] = brier
        
        color = colors.get(model_name, "#333333")
        ax1.plot(prob_pred, prob_true, marker="o", lw=2.2, label=f"{model_name} (Brier={brier:.4f})", color=color)

    ax1.set_xlabel("Mean Predicted Probability", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Empirical Outbreak Fraction", fontsize=11, fontweight="bold")
    ax1.set_title("A. Probability Calibration Reliability Diagram", fontsize=12, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.set_xlim([-0.02, 1.02])
    ax1.set_ylim([-0.02, 1.02])

    # Bar chart of Brier Scores
    model_names_list = list(brier_scores.keys())
    brier_vals = [brier_scores[m] for m in model_names_list]
    bar_colors = [colors[m] for m in model_names_list]

    bars = ax2.barh(model_names_list, brier_vals, color=bar_colors, alpha=0.88, edgecolor="#212529", height=0.55)
    ax2.set_xlabel("Brier Score (Lower is Better Calibration)", fontsize=11, fontweight="bold")
    ax2.set_title("B. Overall Calibration Error Across Spatial Blocks", fontsize=12, fontweight="bold", pad=10)
    ax2.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax2.invert_yaxis()

    for bar in bars:
        w = bar.get_width()
        ax2.text(w + 0.0015, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", ha="left", fontsize=10, fontweight="bold")

    ax2.set_xlim([0, max(brier_vals) * 1.25])
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved Calibration Curves to: {save_path}")


# ==============================================================================
# FIGURE B: SHAP ATTRIBUTION & GROUPED DOMAIN IMPORTANCE
# ==============================================================================

def generate_shap_and_domain_importance(
    df_train: pd.DataFrame,
    preprocessor: FoldPreprocessor,
    feature_cols: List[str],
    target_col: str,
    save_path: str
):
    X_trans = preprocessor.fit_transform(df_train[feature_cols])
    y_train = df_train[target_col].values
    retained_names = preprocessor.features_retained_

    # Fit XGBoost for SHAP
    pos_weight = (len(y_train) - np.sum(y_train)) / np.sum(y_train)
    model = xgb.XGBClassifier(
        n_estimators=150, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=pos_weight, eval_metric="logloss",
        random_state=42, n_jobs=-1
    )
    model.fit(X_trans, y_train)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_trans)

    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    shap_df = pd.DataFrame({"feature": retained_names, "importance": mean_abs_shap})
    shap_df = shap_df.sort_values(by="importance", ascending=False)

    # Domain Grouping
    def categorize_feature(feat: str) -> str:
        f = feat.lower()
        if "wb_" in f or "dist_" in f and ("7d" in f or "14d" in f or "30d" in f):
            return "Wild Bird Migration Dynamics"
        elif "ch_" in f or "dk_" in f or "phi" in f:
            return "Domestic Poultry Density"
        elif "temp_" in f or "precip_" in f or "wind_" in f:
            return "Meteorological & Climate"
        elif "water_" in f or "flooded_" in f or "seasonal" in f or "permanent" in f:
            return "Wetlands & Hydrology"
        else:
            return "Land Cover & Infrastructure"

    shap_df["domain"] = shap_df["feature"].apply(categorize_feature)
    domain_df = shap_df.groupby("domain")["importance"].sum().reset_index()
    domain_df["percent"] = (domain_df["importance"] / domain_df["importance"].sum()) * 100
    domain_df = domain_df.sort_values(by="percent", ascending=False)

    # Clean display names for top 15 features
    name_map = {
        "log_wb_10km_lag0": "Wild Bird Density (10km, Lag 0)",
        "log_wb_10km_lag1": "Wild Bird Density (10km, Lag 1)",
        "log_wb_25km_lag0": "Wild Bird Density (25km, Lag 0)",
        "log_wb_50km_lag0": "Wild Bird Density (50km, Lag 0)",
        "log10_ch_10km": "Chicken Farm Density (10km)",
        "log10_dk_10km": "Duck Farm Density (10km)",
        "phi_index_10km": "Poultry Exposure Index (phi)",
        "dist_permanent_km": "Distance to Permanent Water (km)",
        "dist_seasonal_km": "Distance to Seasonal Wetland (km)",
        "temp_mean_c_7d": "Mean Temperature (7-day)",
        "precip_mm_7d": "Precipitation (7-day)",
        "NDVI_14d_r10": "Vegetation Index (NDVI 14-day)",
        "dist_highway_km": "Distance to Highway (km)",
        "crops_14d_r10": "Cropland Coverage (14-day)",
        "built_14d_r10": "Built Environment (14-day)"
    }

    top15 = shap_df.head(15).copy()
    top15["display_name"] = top15["feature"].apply(lambda x: name_map.get(x, x))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), dpi=300, gridspec_kw={"width_ratios": [1.4, 1.0]})

    # Panel 1: Top Features Horizontal Bar
    domain_palette = {
        "Wild Bird Migration Dynamics": "#1b9e77",
        "Domestic Poultry Density": "#d95f02",
        "Meteorological & Climate": "#7570b3",
        "Wetlands & Hydrology": "#386cb0",
        "Land Cover & Infrastructure": "#66a61e"
    }
    bar_colors = [domain_palette.get(d, "#999999") for d in top15["domain"]]

    bars = ax1.barh(top15["display_name"], top15["importance"], color=bar_colors, edgecolor="#212529", height=0.6, alpha=0.9)
    ax1.set_xlabel("Mean |SHAP Value| (Predictive Impact on Outbreak Odds)", fontsize=11, fontweight="bold")
    ax1.set_title("A. Top 15 Predictors of Outbreak Occurrence (SHAP Feature Attribution)", fontsize=12, fontweight="bold", pad=10)
    ax1.invert_yaxis()
    ax1.grid(True, axis="x", linestyle=":", alpha=0.5)

    # Panel 2: Domain Contribution Donut Chart
    domain_colors = [domain_palette.get(d, "#999999") for d in domain_df["domain"]]
    wedges, texts, autotexts = ax2.pie(
        domain_df["percent"],
        labels=domain_df["domain"],
        autopct="%1.1f%%",
        pctdistance=0.75,
        startangle=140,
        colors=domain_colors,
        wedgeprops=dict(width=0.45, edgecolor="#ffffff", linewidth=2)
    )
    for at in autotexts:
        at.set_fontsize(10)
        at.set_fontweight("bold")
    for t in texts:
        t.set_fontsize(10)

    ax2.set_title("B. Relative Contribution by Ecological Domain", fontsize=12, fontweight="bold", pad=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved SHAP Feature Importance to: {save_path}")


# ==============================================================================
# FIGURE C: SPATIAL BLOCK CROSS-VALIDATION MAP
# ==============================================================================

def generate_spatial_cv_blocks_map(
    df_train: pd.DataFrame,
    prov_gdf: gpd.GeoDataFrame,
    save_path: str
):
    # Perform Spatial K-Means on lat/long
    coords = df_train[["latitude", "longitude"]].values
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    blocks = kmeans.fit_predict(coords) + 1
    df_train_copy = df_train.copy()
    df_train_copy["spatial_block"] = blocks

    gdf_train = gpd.GeoDataFrame(
        df_train_copy,
        geometry=gpd.points_from_xy(df_train_copy["longitude"], df_train_copy["latitude"]),
        crs="EPSG:4326"
    ).to_crs(epsg=3978)

    fig, ax = plt.subplots(figsize=(13, 9.5), dpi=300)
    ax.set_facecolor("#f8f9fa")

    # Province outline
    if not prov_gdf.empty:
        prov_gdf.plot(ax=ax, color="#f1f3f5", edgecolor="#adb5bd", linewidth=0.7)

    # 5 block colors
    block_colors = {
        1: "#1f77b4",
        2: "#ff7f0e",
        3: "#2ca02c",
        4: "#d62728",
        5: "#9467bd"
    }

    # Plot pseudo-absences
    for b in range(1, 6):
        sub_b = gdf_train[(gdf_train["spatial_block"] == b) & (gdf_train["status"] == 0)]
        ax.scatter(
            sub_b.geometry.x, sub_b.geometry.y,
            c=block_colors[b], s=35, alpha=0.6,
            label=f"Block {b} Background (N={len(sub_b)})",
            edgecolors="none"
        )

    # Plot outbreak cases
    for b in range(1, 6):
        sub_pos = gdf_train[(gdf_train["spatial_block"] == b) & (gdf_train["status"] == 1)]
        ax.scatter(
            sub_pos.geometry.x, sub_pos.geometry.y,
            c=block_colors[b], s=90, alpha=0.95,
            marker="^", edgecolor="black", linewidth=1.2,
            label=f"Block {b} Confirmed Case (N={len(sub_pos)})"
        )

    if not prov_gdf.empty:
        prov_gdf.boundary.plot(ax=ax, color="#495057", linewidth=0.8, alpha=0.8)

    ax.set_title("5-Fold Spatial Block Partitioning (Zero-Leakage Leave-One-Group-Out CV)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Easting (EPSG:3978 - Canada Atlas Lambert)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Northing (EPSG:3978 - Canada Atlas Lambert)", fontsize=10, fontweight="bold")
    ax.legend(loc="lower left", ncol=2, frameon=True, fontsize=8.5, facecolor="white", edgecolor="#adb5bd")
    ax.grid(True, linestyle=":", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved Spatial CV Blocks Map to: {save_path}")


# ==============================================================================
# FIGURE D: SURVEILLANCE CUMULATIVE GAIN / CAPTURE CURVE
# ==============================================================================

def generate_cumulative_gain_curves(
    cv_y_true: Dict[str, List[np.ndarray]],
    cv_y_prob: Dict[str, List[np.ndarray]],
    save_path: str
):
    fig, ax = plt.subplots(figsize=(9, 7), dpi=300)
    ax.set_facecolor("#ffffff")

    colors = {
        "Random Forest (Balanced)": "#2b5c8f",
        "LightGBM": "#2ca02c",
        "Tuned XGBoost (Baseline)": "#d95f02",
        "TabM (Deep Tabular)": "#7570b3",
        "Bagging PU Learning": "#e7298a"
    }

    # Baseline diagonal (random screening)
    ax.plot([0, 100], [0, 100], "k--", label="Random Surveillance (Baseline)", lw=1.5, alpha=0.7)

    for model_name in cv_y_prob.keys():
        all_y = np.concatenate(cv_y_true[model_name])
        all_p = np.concatenate(cv_y_prob[model_name])

        sorted_indices = np.argsort(all_p)[::-1]
        sorted_y = all_y[sorted_indices]

        cumulative_positives = np.cumsum(sorted_y)
        total_positives = np.sum(sorted_y)
        
        pct_screened = np.linspace(0, 100, len(sorted_y))
        pct_captured = (cumulative_positives / total_positives) * 100
        
        # Calculate Capture @ 10%
        idx_10 = int(len(sorted_y) * 0.10)
        cap_10 = pct_captured[idx_10]

        color = colors.get(model_name, "#333333")
        ax.plot(pct_screened, pct_captured, label=f"{model_name} (Top 10% detects {cap_10:.1f}%)", lw=2.2, color=color)

    # Highlight 10% threshold
    ax.axvline(10, color="gray", linestyle=":", alpha=0.7)
    ax.text(11, 15, "10% Targeted Territory", fontsize=9.5, color="#495057", rotation=90)

    ax.set_xlabel("Cumulative % of Territory Screened (Ranked by Predicted Risk)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Cumulative % of Confirmed Outbreaks Captured", fontsize=11, fontweight="bold")
    ax.set_title("Epidemiological Surveillance Efficiency Curve (Cumulative Outbreak Capture)", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, fontsize=9.5, facecolor="white", edgecolor="#adb5bd")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_xlim([0, 100])
    ax.set_ylim([0, 102])

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved Cumulative Gain Curve to: {save_path}")


# ==============================================================================
# FIGURE E: MULTI-MODEL UNCERTAINTY & CONSENSUS MAP
# ==============================================================================

def generate_spatial_uncertainty_map(
    grid_gdf: gpd.GeoDataFrame,
    points_14_gdf: gpd.GeoDataFrame,
    prov_gdf: gpd.GeoDataFrame,
    risk_cols: List[str],
    save_path: str
):
    # Compute Ensemble Mean and Standard Deviation across 5 models
    risk_matrix = grid_gdf[risk_cols].values
    mean_risk = np.mean(risk_matrix, axis=1)
    std_risk = np.std(risk_matrix, axis=1)

    grid_gdf["ensemble_mean"] = mean_risk
    grid_gdf["ensemble_std"] = std_risk

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 9.5), dpi=300)

    # Panel 1: Ensemble Mean Consensus Risk
    ax1.set_facecolor("#f8f9fa")
    if not prov_gdf.empty:
        prov_gdf.plot(ax=ax1, color="#e9ecef", edgecolor="#adb5bd", linewidth=0.5, alpha=0.9)
    grid_gdf.plot(column="ensemble_mean", ax=ax1, cmap="viridis", vmin=0.0, vmax=1.0, edgecolor="none", alpha=0.95)
    if not prov_gdf.empty:
        prov_gdf.boundary.plot(ax=ax1, color="#495057", linewidth=0.6, alpha=0.8)
    if not points_14_gdf.empty:
        points_14_gdf.plot(ax=ax1, color="white", edgecolor="black", linewidth=1.2, markersize=50, marker="o", label="14 Observed Outbreak Cases")

    norm1 = Normalize(vmin=0.0, vmax=1.0)
    sm1 = plt.cm.ScalarMappable(cmap="viridis", norm=norm1)
    sm1.set_array([])
    cbar1 = fig.colorbar(sm1, ax=ax1, orientation="vertical", shrink=0.65, pad=0.02)
    cbar1.set_label("Ensemble Consensus Risk Probability", fontsize=10, fontweight="bold")
    ax1.set_title("A. Multi-Model Ensemble Consensus Risk (Mean Probability)", fontsize=13, fontweight="bold", pad=10)
    ax1.legend(loc="lower left", frameon=True, fontsize=9.5)
    ax1.add_artist(ScaleBar(1, units="m", location="lower right", box_alpha=0.5, scale_formatter=lambda value, unit: f"{value/1000:,.0f} km"))
    ax1.set_axis_off()

    # Panel 2: Epistemic Uncertainty (Standard Deviation across models)
    ax2.set_facecolor("#f8f9fa")
    if not prov_gdf.empty:
        prov_gdf.plot(ax=ax2, color="#e9ecef", edgecolor="#adb5bd", linewidth=0.5, alpha=0.9)
    grid_gdf.plot(column="ensemble_std", ax=ax2, cmap="magma", vmin=0.0, vmax=0.35, edgecolor="none", alpha=0.95)
    if not prov_gdf.empty:
        prov_gdf.boundary.plot(ax=ax2, color="#495057", linewidth=0.6, alpha=0.8)
    if not points_14_gdf.empty:
        points_14_gdf.plot(ax=ax2, color="cyan", edgecolor="black", linewidth=1.2, markersize=50, marker="o", label="14 Observed Outbreak Cases")

    norm2 = Normalize(vmin=0.0, vmax=0.35)
    sm2 = plt.cm.ScalarMappable(cmap="magma", norm=norm2)
    sm2.set_array([])
    cbar2 = fig.colorbar(sm2, ax=ax2, orientation="vertical", shrink=0.65, pad=0.02)
    cbar2.set_label("Epistemic Uncertainty (Standard Deviation σ)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Spatial Model Disagreement / Epistemic Uncertainty (σ across 5 Models)", fontsize=13, fontweight="bold", pad=10)
    ax2.legend(loc="lower left", frameon=True, fontsize=9.5)
    ax2.add_artist(ScaleBar(1, units="m", location="lower right", box_alpha=0.5, scale_formatter=lambda value, unit: f"{value/1000:,.0f} km"))
    ax2.set_axis_off()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved Multi-Model Uncertainty Map to: {save_path}")


# ==============================================================================
# MAIN ORCHESTRATOR
# ==============================================================================

def run_all():
    output_dir = "benchmark_results"
    os.makedirs(output_dir, exist_ok=True)

    train_data_path = "data/Final_Geospatial_Modeling_Data_with_Coords.csv"
    eval_comp_path = "data/Final_Risk_Oct27_Complete.csv"
    eval_ready_path = "data/Canada_Oct27_Normalized_READY.csv"

    df_train = pd.read_csv(train_data_path)
    df_eval_comp = pd.read_csv(eval_comp_path, low_memory=False)
    df_eval_ready = pd.read_csv(eval_ready_path)

    # Parse coords for eval
    def parse_coords(geom_str):
        c = str(geom_str).replace("c(", "").replace(")", "")
        parts = [float(p.strip()) for p in c.split(",")]
        return parts[0], parts[1]

    coords_parsed = [parse_coords(g) for g in df_eval_ready["geometry"]]
    df_eval_ready["longitude"] = [c[0] for c in coords_parsed]
    df_eval_ready["latitude"] = [c[1] for c in coords_parsed]

    df_eval = df_eval_comp.drop(columns=["longitude", "latitude"], errors="ignore").merge(
        df_eval_ready[["cell_id", "longitude", "latitude"]], on="cell_id", how="inner"
    )

    target_col = "status"
    coord_cols = ["longitude", "latitude"]
    meta_cols = ["cell_id", "date", target_col]
    feature_cols = [c for c in df_train.columns if c not in meta_cols + coord_cols]

    prov_gdf = load_canada_provinces()

    # 1. Generate Spatial CV Blocks Map (Figure C)
    logging.info("Generating Spatial CV Blocks Map...")
    generate_spatial_cv_blocks_map(
        df_train=df_train,
        prov_gdf=prov_gdf,
        save_path=os.path.join(output_dir, "spatial_cv_blocks_canada_map.png")
    )

    # 2. Generate SHAP and Domain Importance (Figure B)
    logging.info("Generating SHAP and Domain Importance...")
    preprocessor = FoldPreprocessor(nzv_threshold=0.95, correlation_threshold=0.90)
    generate_shap_and_domain_importance(
        df_train=df_train,
        preprocessor=preprocessor,
        feature_cols=feature_cols,
        target_col=target_col,
        save_path=os.path.join(output_dir, "shap_feature_importance_breakdown.png")
    )

    # 3. Perform 5-Fold Leave-One-Group-Out Cross-Validation to harvest CV probabilities
    logging.info("Running Leave-One-Group-Out Spatial CV across 5 models for Calibration & Gain Curves...")
    coords = df_train[["latitude", "longitude"]].values
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    blocks = kmeans.fit_predict(coords)
    df_train["spatial_block"] = blocks

    models_config = {
        "Random Forest (Balanced)": lambda: RandomForestClassifier(n_estimators=300, max_depth=14, class_weight="balanced", random_state=42, n_jobs=-1),
        "LightGBM": lambda: lgb.LGBMClassifier(n_estimators=150, max_depth=6, learning_rate=0.05, random_state=42, verbosity=-1, n_jobs=-1),
        "Tuned XGBoost (Baseline)": lambda: xgb.XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=42, n_jobs=-1),
        "TabM (Deep Tabular)": lambda: TabMClassifierWrapper(epochs=35, random_state=42),
        "Bagging PU Learning": lambda: BaggingPULearningClassifier(n_estimators=25, random_state=42)
    }

    cv_y_true = {m: [] for m in models_config.keys()}
    cv_y_prob = {m: [] for m in models_config.keys()}

    for fold in range(5):
        train_idx = np.where(blocks != fold)[0]
        test_idx = np.where(blocks == fold)[0]

        X_tr = df_train.iloc[train_idx][feature_cols]
        y_tr = df_train.iloc[train_idx][target_col].values
        X_te = df_train.iloc[test_idx][feature_cols]
        y_te = df_train.iloc[test_idx][target_col].values

        fold_prep = FoldPreprocessor(nzv_threshold=0.95, correlation_threshold=0.90)
        X_tr_proc = fold_prep.fit_transform(X_tr)
        X_te_proc = fold_prep.transform(X_te)

        for m_name, model_fn in models_config.items():
            clf = model_fn()
            # Handle scale_pos_weight for boosting
            if m_name in ["LightGBM", "Tuned XGBoost (Baseline)"]:
                pos_w = (len(y_tr) - np.sum(y_tr)) / np.sum(y_tr)
                clf.set_params(scale_pos_weight=pos_w)
            clf.fit(X_tr_proc, y_tr)
            p = clf.predict_proba(X_te_proc)[:, 1]
            cv_y_true[m_name].append(y_te)
            cv_y_prob[m_name].append(p)

    # 4. Generate Calibration Reliability Curves (Figure A)
    logging.info("Generating Probability Calibration Curves...")
    generate_calibration_curves(
        cv_y_true=cv_y_true,
        cv_y_prob=cv_y_prob,
        save_path=os.path.join(output_dir, "calibration_reliability_curves.png")
    )

    # 5. Generate Surveillance Cumulative Gain Curves (Figure D)
    logging.info("Generating Surveillance Efficiency Gain Curves...")
    generate_cumulative_gain_curves(
        cv_y_true=cv_y_true,
        cv_y_prob=cv_y_prob,
        save_path=os.path.join(output_dir, "surveillance_cumulative_gain_curve.png")
    )

    # 6. Generate Multi-Model Uncertainty Map (Figure E)
    logging.info("Generating Multi-Model Uncertainty and Consensus Map...")
    # Load previously predicted 5 model probabilities
    rf_csv = pd.read_csv(os.path.join(output_dir, "Model_Risk_Outputs/Risk_Random_Forest_2025_10_27.csv"))
    lgb_csv = pd.read_csv(os.path.join(output_dir, "Model_Risk_Outputs/Risk_LightGBM_2025_10_27.csv"))
    xgb_csv = pd.read_csv(os.path.join(output_dir, "Model_Risk_Outputs/Risk_Tuned_XGBoost_2025_10_27.csv"))
    tabm_csv = pd.read_csv(os.path.join(output_dir, "Model_Risk_Outputs/Risk_TabM_Neural_2025_10_27.csv"))
    pu_csv = pd.read_csv(os.path.join(output_dir, "Model_Risk_Outputs/Risk_Bagging_PULearn_2025_10_27.csv"))

    eval_coords_df = df_eval[["cell_id", "longitude", "latitude"]].copy()
    pts_gdf = gpd.GeoDataFrame(
        eval_coords_df, 
        geometry=gpd.points_from_xy(eval_coords_df.longitude, eval_coords_df.latitude), 
        crs="EPSG:4326"
    ).to_crs(epsg=3978)

    half_res = 5000.0
    polygons_10km = [
        box(pt.x - half_res, pt.y - half_res, pt.x + half_res, pt.y + half_res)
        for pt in pts_gdf.geometry
    ]
    grid_gdf = gpd.GeoDataFrame(eval_coords_df, geometry=polygons_10km, crs="EPSG:3978")

    grid_gdf["risk_rf"] = rf_csv["risk_random_forest"].values
    grid_gdf["risk_lgb"] = lgb_csv["risk_lightgbm"].values
    grid_gdf["risk_xgb"] = xgb_csv["risk_tuned_xgboost"].values
    grid_gdf["risk_tabm"] = tabm_csv["risk_tabm_neural"].values
    grid_gdf["risk_pu"] = pu_csv["risk_bagging_pulearn"].values

    pos_df = df_train[(df_train["date"] == "10/27/2025") & (df_train["status"] == 1)][["cell_id", "longitude", "latitude"]].drop_duplicates(subset=["cell_id"])
    points_14_gdf = gpd.GeoDataFrame(
        pos_df, 
        geometry=gpd.points_from_xy(pos_df.longitude, pos_df.latitude), 
        crs="EPSG:4326"
    ).to_crs(epsg=3978)

    generate_spatial_uncertainty_map(
        grid_gdf=grid_gdf,
        points_14_gdf=points_14_gdf,
        prov_gdf=prov_gdf,
        risk_cols=["risk_rf", "risk_lgb", "risk_xgb", "risk_tabm", "risk_pu"],
        save_path=os.path.join(output_dir, "multi_model_spatial_uncertainty_map.png")
    )

    logging.info("=== All Additional Manuscript Figures Generated Successfully! ===")


if __name__ == "__main__":
    run_all()
