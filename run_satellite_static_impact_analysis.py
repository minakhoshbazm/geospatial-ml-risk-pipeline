"""
Satellite Earth Observation & Static Data Impact Analysis on HPAI Risk Models
=============================================================================
Conducts a systematic ablation study and interpretability analysis to evaluate:
  1. Dynamic Satellite Earth Observation (53 features: NDVI, Crops, Flooded Veg, Water, Snow/Ice)
  2. Static Infrastructure & Landscape (5 features: Road density, Highway distance, Water distance)
  3. Biological Host & Vector Modalities (Poultry farm density, Wild bird activity)
  4. Climate & Meteorological Conditions

Generates:
  - Quantitative ablation summary CSV across 5-Fold Leave-One-Group-Out Spatial CV.
  - Figure 1: Modality Ablation Performance Bar/Waterfall Chart (`modality_ablation_performance_waterfall.png`)
  - Figure 2: SHAP Non-Linear Partial Dependence Plots (`satellite_static_shap_dependence_pdp.png`)
  - Figure 3: Spatial Risk Delta Map across Canada (`satellite_spatial_delta_risk_map.png`)
  - Figure 4: Surveillance Gain Comparison Curve (`modality_surveillance_gain_comparison.png`)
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
from matplotlib.colors import Normalize, TwoSlopeNorm
from shapely.geometry import Point, box
from matplotlib_scalebar.scalebar import ScaleBar
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, brier_score_loss, f1_score
import xgboost as xgb
import lightgbm as lgb
import shap

from generate_all_model_risk_maps import FoldPreprocessor, load_canada_provinces

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")

# Aesthetics
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#495057"
plt.rcParams["axes.linewidth"] = 1.0


# ==============================================================================
# 1. MODALITY PARTITIONING & ABLATION RUNNER
# ==============================================================================

def get_feature_modalities(all_features: List[str]) -> Dict[str, List[str]]:
    satellite_feats = [c for c in all_features if any(k in c.lower() for k in ['ndvi', 'crops', 'built', 'flooded', 'snow_and_ice', 'water', 'seasonal_frac', 'permanent_frac'])]
    static_infra_feats = [c for c in all_features if any(k in c.lower() for k in ['highway', 'road_dens', 'dist_seasonal', 'dist_permanent'])]
    wildbird_feats = [c for c in all_features if 'wb' in c.lower() or ('dist_' in c.lower() and ('7d' in c.lower() or '14d' in c.lower() or '30d' in c.lower()))]
    poultry_feats = [c for c in all_features if any(k in c.lower() for k in ['ch_', 'dk_', 'phi_index'])]
    climate_feats = [c for c in all_features if any(k in c.lower() for k in ['temp_', 'precip_', 'wind_'])]

    return {
        "Satellite Earth Observation": satellite_feats,
        "Static Infrastructure": static_infra_feats,
        "Wild Bird Migration": wildbird_feats,
        "Domestic Poultry Density": poultry_feats,
        "Climate & Meteorology": climate_feats
    }


def evaluate_modality_ablation(df_train: pd.DataFrame, feature_subsets: Dict[str, List[str]], blocks: np.ndarray) -> pd.DataFrame:
    results_list = []
    target_col = "status"

    for exp_name, feat_cols in feature_subsets.items():
        logging.info(f"Evaluating Modality Scenario: {exp_name} ({len(feat_cols)} features)...")
        fold_aucs, fold_praucs, fold_briers, fold_f1s, fold_top10_captures = [], [], [], [], []

        for fold in range(5):
            train_idx = np.where(blocks != fold)[0]
            test_idx = np.where(blocks == fold)[0]

            X_tr = df_train.iloc[train_idx][feat_cols]
            y_tr = df_train.iloc[train_idx][target_col].values
            X_te = df_train.iloc[test_idx][feat_cols]
            y_te = df_train.iloc[test_idx][target_col].values

            preprocessor = FoldPreprocessor(nzv_threshold=0.95, correlation_threshold=0.90)
            X_tr_proc = preprocessor.fit_transform(X_tr)
            X_te_proc = preprocessor.transform(X_te)

            pos_w = (len(y_tr) - np.sum(y_tr)) / np.sum(y_tr)
            clf = xgb.XGBClassifier(
                n_estimators=150, max_depth=5, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=pos_w, eval_metric="logloss",
                random_state=42, n_jobs=-1
            )
            clf.fit(X_tr_proc, y_tr)
            probs = clf.predict_proba(X_te_proc)[:, 1]

            # Metrics
            roc = roc_auc_score(y_te, probs)
            prec, rec, _ = precision_recall_curve(y_te, probs)
            pr_auc = auc(rec, prec)
            brier = brier_score_loss(y_te, probs)
            
            # F1 optimal
            f1_scores = 2 * (prec * rec) / np.maximum(prec + rec, 1e-8)
            f1_opt = np.nanmax(f1_scores)

            # Top 10% Territory Capture
            sorted_idx = np.argsort(probs)[::-1]
            sorted_y = y_te[sorted_idx]
            k_10 = max(1, int(len(sorted_y) * 0.10))
            capture_10 = np.sum(sorted_y[:k_10]) / np.sum(sorted_y)

            fold_aucs.append(roc)
            fold_praucs.append(pr_auc)
            fold_briers.append(brier)
            fold_f1s.append(f1_opt)
            fold_top10_captures.append(capture_10)

        results_list.append({
            "Scenario": exp_name,
            "Feature_Count": len(feat_cols),
            "Spatial_PR_AUC": np.mean(fold_praucs),
            "Spatial_PR_AUC_Std": np.std(fold_praucs),
            "Spatial_PR_AUC_CI_95": 1.96 * np.std(fold_praucs) / np.sqrt(len(fold_praucs)),
            "Spatial_ROC_AUC": np.mean(fold_aucs),
            "Spatial_ROC_AUC_Std": np.std(fold_aucs),
            "Spatial_ROC_AUC_CI_95": 1.96 * np.std(fold_aucs) / np.sqrt(len(fold_aucs)),
            "Brier_Score": np.mean(fold_briers),
            "Brier_Score_Std": np.std(fold_briers),
            "Brier_Score_CI_95": 1.96 * np.std(fold_briers) / np.sqrt(len(fold_briers)),
            "F1_Score": np.mean(fold_f1s),
            "Outbreak_Capture_at_10pct": np.mean(fold_top10_captures) * 100
        })

    return pd.DataFrame(results_list)


# ==============================================================================
# 2. FIGURE 1: ABLATION PERFORMANCE WATERFALL / BAR CHART
# ==============================================================================

def plot_ablation_waterfall(ablation_df: pd.DataFrame, save_path: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5), dpi=300)

    # Sort scenarios
    df_sorted = ablation_df.copy()
    
    colors = ["#2b5c8f", "#d95f02", "#e7298a", "#7570b3", "#1b9e77", "#66a61e", "#386cb0", "#e6ab02"]
    colors = colors[:len(df_sorted)]

    # Panel 1: Spatial PR-AUC
    bars1 = ax1.barh(df_sorted["Scenario"], df_sorted["Spatial_PR_AUC"], xerr=df_sorted["Spatial_PR_AUC_Std"], color=colors, edgecolor="#212529", height=0.55, alpha=0.88, capsize=4)
    ax1.set_xlabel("Spatial PR-AUC (Precision-Recall AUC)", fontsize=11, fontweight="bold")
    ax1.set_title("A. Impact of Modality Ablation on Spatial PR-AUC", fontsize=12, fontweight="bold", pad=10)
    ax1.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax1.set_xlim([0.50, 1.00])
    ax1.invert_yaxis()

    for bar in bars1:
        w = bar.get_width()
        ax1.text(w + 0.01, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", ha="left", fontsize=9.5, fontweight="bold")

    # Panel 2: Capture Rate @ Top 10% Territory
    bars2 = ax2.barh(df_sorted["Scenario"], df_sorted["Outbreak_Capture_at_10pct"], color=colors, edgecolor="#212529", height=0.55, alpha=0.88)
    ax2.set_xlabel("% of Confirmed Outbreaks Captured in Top 10% Land Area", fontsize=11, fontweight="bold")
    ax2.set_title("B. Operational Surveillance Efficiency @ Top 10% Territory", fontsize=12, fontweight="bold", pad=10)
    ax2.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax2.set_xlim([0, 100])
    ax2.invert_yaxis()

    for bar in bars2:
        w = bar.get_width()
        ax2.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", ha="left", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved Modality Ablation Chart to: {save_path}")


# ==============================================================================
# 3. FIGURE 2: SHAP PARTIAL DEPENDENCE & NON-LINEAR THRESHOLDS
# ==============================================================================

def plot_shap_partial_dependence(
    df_train: pd.DataFrame,
    all_features: List[str],
    target_col: str,
    save_path: str
):
    preprocessor = FoldPreprocessor(nzv_threshold=0.95, correlation_threshold=0.90)
    X_trans = preprocessor.fit_transform(df_train[all_features])
    y_train = df_train[target_col].values
    retained_names = preprocessor.features_retained_

    pos_w = (len(y_train) - np.sum(y_train)) / np.sum(y_train)
    model = xgb.XGBClassifier(
        n_estimators=150, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=pos_w, eval_metric="logloss",
        random_state=42, n_jobs=-1
    )
    model.fit(X_trans, y_train)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_trans)

    # 4 Key Features for Deep Dive: 2 Satellite, 2 Static
    target_feats = [
        ("NDVI_90d_r10", "Satellite: Vegetation Index (NDVI 90d, 10km)", "#1b9e77"),
        ("crops_90d_r10", "Satellite: Agricultural Cropland (90d, 10km)", "#66a61e"),
        ("road_dens_30km", "Static: Road Network Density (30km)", "#d95f02"),
        ("dist_highway_km", "Static: Distance to Major Highway (km)", "#7570b3")
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=300)
    axes = axes.flatten()

    for idx, (raw_feat, clean_title, color) in enumerate(target_feats):
        ax = axes[idx]
        if raw_feat in retained_names:
            feat_idx = retained_names.index(raw_feat)
            feat_vals = X_trans[:, feat_idx]
            feat_shap = shap_values[:, feat_idx]

            # Scatter + Smooth trend
            ax.scatter(feat_vals, feat_shap, alpha=0.35, color=color, s=25, edgecolors="none")
            
            # Binned trendline
            bins = np.linspace(np.percentile(feat_vals, 1), np.percentile(feat_vals, 99), 20)
            bin_centers = 0.5 * (bins[:-1] + bins[1:])
            bin_indices = np.digitize(feat_vals, bins)
            trend_mean = [np.mean(feat_shap[bin_indices == b]) if np.sum(bin_indices == b) > 0 else np.nan for b in range(1, len(bins))]
            
            valid = ~np.isnan(trend_mean)
            ax.plot(bin_centers[valid], np.array(trend_mean)[valid], color="black", lw=2.5, label="Non-Linear Response Trend")

            ax.axhline(0, color="gray", linestyle="--", alpha=0.6)
            ax.set_xlabel(f"Standardized Feature Value: {raw_feat}", fontsize=10, fontweight="bold")
            ax.set_ylabel("SHAP Contribution to Outbreak Log-Odds", fontsize=10, fontweight="bold")
            ax.set_title(clean_title, fontsize=11, fontweight="bold", pad=8)
            ax.grid(True, linestyle=":", alpha=0.4)
            ax.legend(loc="upper right" if idx != 3 else "lower right", fontsize=8.5)

    plt.suptitle("Non-Linear Epidemiological Risk Responses for Satellite Earth Observation & Static Data", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved SHAP Partial Dependence Plots to: {save_path}")


# ==============================================================================
# 4. FIGURE 3: SPATIAL RISK DELTA MAP (Full Model vs. No-Satellite Model)
# ==============================================================================

def generate_spatial_delta_map(
    df_train: pd.DataFrame,
    df_eval: pd.DataFrame,
    all_features: List[str],
    satellite_features: List[str],
    prov_gdf: gpd.GeoDataFrame,
    points_14_gdf: gpd.GeoDataFrame,
    save_path: str
):
    target_col = "status"
    non_satellite_features = [c for c in all_features if c not in satellite_features]

    logging.info("Training Full Model and No-Satellite Model for Canada-Wide Risk Delta Mapping...")

    # 1. Full Model
    prep_full = FoldPreprocessor(nzv_threshold=0.95, correlation_threshold=0.90)
    X_tr_full = prep_full.fit_transform(df_train[all_features])
    X_ev_full = prep_full.transform(df_eval[all_features])
    y_tr = df_train[target_col].values
    pos_w = (len(y_tr) - np.sum(y_tr)) / np.sum(y_tr)

    clf_full = xgb.XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_w, eval_metric="logloss", random_state=42, n_jobs=-1)
    clf_full.fit(X_tr_full, y_tr)
    probs_full = clf_full.predict_proba(X_ev_full)[:, 1]

    # 2. No-Satellite Model
    prep_nosat = FoldPreprocessor(nzv_threshold=0.95, correlation_threshold=0.90)
    X_tr_nosat = prep_nosat.fit_transform(df_train[non_satellite_features])
    X_ev_nosat = prep_nosat.transform(df_eval[non_satellite_features])

    clf_nosat = xgb.XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_w, eval_metric="logloss", random_state=42, n_jobs=-1)
    clf_nosat.fit(X_tr_nosat, y_tr)
    probs_nosat = clf_nosat.predict_proba(X_ev_nosat)[:, 1]

    # Delta: Full - No-Satellite
    delta_risk = probs_full - probs_nosat

    # Build GeoDataFrame
    eval_coords_df = df_eval[["cell_id", "longitude", "latitude"]].copy()
    pts_gdf = gpd.GeoDataFrame(eval_coords_df, geometry=gpd.points_from_xy(eval_coords_df.longitude, eval_coords_df.latitude), crs="EPSG:4326").to_crs(epsg=3978)
    half_res = 5000.0
    polygons_10km = [box(pt.x - half_res, pt.y - half_res, pt.x + half_res, pt.y + half_res) for pt in pts_gdf.geometry]
    grid_gdf = gpd.GeoDataFrame(eval_coords_df, geometry=polygons_10km, crs="EPSG:3978")

    grid_gdf["delta_risk"] = delta_risk
    grid_gdf["prob_full"] = probs_full
    grid_gdf["prob_nosat"] = probs_nosat

    fig, axes = plt.subplots(1, 3, figsize=(26, 9), dpi=300)

    # Panel 1: Full Model
    ax1 = axes[0]
    ax1.set_facecolor("#f8f9fa")
    if not prov_gdf.empty:
        prov_gdf.plot(ax=ax1, color="#e9ecef", edgecolor="#adb5bd", linewidth=0.5)
    grid_gdf.plot(column="prob_full", ax=ax1, cmap="viridis", vmin=0.0, vmax=1.0, edgecolor="none", alpha=0.95)
    if not prov_gdf.empty:
        prov_gdf.boundary.plot(ax=ax1, color="#495057", linewidth=0.6)
    if not points_14_gdf.empty:
        points_14_gdf.plot(ax=ax1, color="white", edgecolor="black", linewidth=1.2, markersize=45, marker="o", label="14 Observed Outbreaks")
    ax1.set_title("A. Full Model Risk (With Satellite EO)", fontsize=13, fontweight="bold", pad=8)
    ax1.legend(loc="lower left", fontsize=9)

    # Panel 2: Without Satellite Model
    ax2 = axes[1]
    ax2.set_facecolor("#f8f9fa")
    if not prov_gdf.empty:
        prov_gdf.plot(ax=ax2, color="#e9ecef", edgecolor="#adb5bd", linewidth=0.5)
    grid_gdf.plot(column="prob_nosat", ax=ax2, cmap="viridis", vmin=0.0, vmax=1.0, edgecolor="none", alpha=0.95)
    if not prov_gdf.empty:
        prov_gdf.boundary.plot(ax=ax2, color="#495057", linewidth=0.6)
    if not points_14_gdf.empty:
        points_14_gdf.plot(ax=ax2, color="white", edgecolor="black", linewidth=1.2, markersize=45, marker="o")
    ax2.set_title("B. Model Without Satellite Data (Ablated)", fontsize=13, fontweight="bold", pad=8)

    # Panel 3: Spatial Delta Map (Full - NoSatellite)
    ax3 = axes[2]
    ax3.set_facecolor("#f8f9fa")
    if not prov_gdf.empty:
        prov_gdf.plot(ax=ax3, color="#e9ecef", edgecolor="#adb5bd", linewidth=0.5)
    
    # Diverging colormap centered at 0
    div_norm = TwoSlopeNorm(vmin=-0.40, vcenter=0.0, vmax=0.40)
    grid_gdf.plot(column="delta_risk", ax=ax3, cmap="coolwarm", norm=div_norm, edgecolor="none", alpha=0.95)
    if not prov_gdf.empty:
        prov_gdf.boundary.plot(ax=ax3, color="#495057", linewidth=0.6)
    if not points_14_gdf.empty:
        points_14_gdf.plot(ax=ax3, color="yellow", edgecolor="black", linewidth=1.2, markersize=50, marker="o", label="14 Observed Outbreaks")
    ax3.set_title("C. Spatial Risk Refinement (Δ Risk: Full − No-Satellite)", fontsize=13, fontweight="bold", pad=8)
    ax3.legend(loc="lower left", fontsize=9)

    ax1.set_axis_off()
    ax2.set_axis_off()
    ax3.set_axis_off()

    # Scale bars for all subplots
    for ax in [ax1, ax2, ax3]:
        ax.add_artist(ScaleBar(1, units="m", location="lower right", box_alpha=0.5, scale_formatter=lambda value, unit: f"{value/1000:,.0f} km"))

    # Colorbars
    sm1 = plt.cm.ScalarMappable(cmap="viridis", norm=Normalize(0, 1))
    cbar1 = fig.colorbar(sm1, ax=[ax1, ax2], orientation="horizontal", fraction=0.03, pad=0.03, aspect=30)
    cbar1.set_label("Outbreak Risk Probability (0.0 – 1.0)", fontsize=10, fontweight="bold")

    sm3 = plt.cm.ScalarMappable(cmap="coolwarm", norm=div_norm)
    cbar3 = fig.colorbar(sm3, ax=ax3, orientation="horizontal", fraction=0.03, pad=0.03, aspect=20)
    cbar3.set_label("Δ Risk Probability (Red = Risk Increased, Blue = Risk Reduced)", fontsize=10, fontweight="bold")

    plt.suptitle("Geographic Value of Satellite Remote Sensing Data in Resolving HPAI Risk Zones", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved Spatial Risk Delta Map to: {save_path}")


# ==============================================================================
# 5. FIGURE 4: SURVEILLANCE GAIN COMPARISON UNDER ABLATIONS
# ==============================================================================

def plot_modality_surveillance_gain(
    df_train: pd.DataFrame,
    blocks: np.ndarray,
    feature_subsets: Dict[str, List[str]],
    save_path: str
):
    target_col = "status"
    fig, ax = plt.subplots(figsize=(9.5, 7.5), dpi=300)
    ax.set_facecolor("#ffffff")
    ax.plot([0, 100], [0, 100], "k--", label="Random Baseline", lw=1.5, alpha=0.7)

    colors = {
        "Full Model (All Features)": "#2b5c8f",
        "Without Satellite EO": "#d95f02",
        "Without Static Infrastructure": "#7570b3",
        "Without Satellite & Static Data": "#e7298a",
        "Satellite EO Only": "#1b9e77",
        "Host & Wild Bird Only": "#e6ab02"
    }

    for exp_name, feat_cols in feature_subsets.items():
        if exp_name not in colors:
            continue

        all_y, all_p = [], []
        for fold in range(5):
            train_idx = np.where(blocks != fold)[0]
            test_idx = np.where(blocks == fold)[0]

            X_tr = df_train.iloc[train_idx][feat_cols]
            y_tr = df_train.iloc[train_idx][target_col].values
            X_te = df_train.iloc[test_idx][feat_cols]
            y_te = df_train.iloc[test_idx][target_col].values

            preprocessor = FoldPreprocessor(nzv_threshold=0.95, correlation_threshold=0.90)
            X_tr_proc = preprocessor.fit_transform(X_tr)
            X_te_proc = preprocessor.transform(X_te)

            pos_w = (len(y_tr) - np.sum(y_tr)) / np.sum(y_tr)
            clf = xgb.XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_w, eval_metric="logloss", random_state=42, n_jobs=-1)
            clf.fit(X_tr_proc, y_tr)
            p = clf.predict_proba(X_te_proc)[:, 1]

            all_y.extend(y_te)
            all_p.extend(p)

        all_y = np.array(all_y)
        all_p = np.array(all_p)

        sorted_indices = np.argsort(all_p)[::-1]
        sorted_y = all_y[sorted_indices]
        cum_pos = np.cumsum(sorted_y)
        total_pos = np.sum(sorted_y)

        pct_screened = np.linspace(0, 100, len(sorted_y))
        pct_captured = (cum_pos / total_pos) * 100

        k10_val = pct_captured[int(len(sorted_y) * 0.10)]
        ax.plot(pct_screened, pct_captured, label=f"{exp_name} (Top 10% = {k10_val:.1f}%)", lw=2.2, color=colors[exp_name])

    ax.axvline(10, color="gray", linestyle=":", alpha=0.7)
    ax.set_xlabel("Cumulative % of Canadian Territory Screened (Ranked by Risk)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Cumulative % of Confirmed Outbreaks Captured", fontsize=11, fontweight="bold")
    ax.set_title("Surveillance Capture Efficiency Across Feature Modality Subsets", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, fontsize=9.5, facecolor="white", edgecolor="#adb5bd")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_xlim([0, 100])
    ax.set_ylim([0, 102])

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved Modality Surveillance Gain Curve to: {save_path}")


# ==============================================================================
# MAIN EXECUTION PIPELINE
# ==============================================================================

def run_modality_analysis_pipeline():
    output_dir = "benchmark_results/modality_analysis"
    os.makedirs(output_dir, exist_ok=True)

    train_data_path = "data/Final_Geospatial_Modeling_Data_with_Coords.csv"
    eval_comp_path = "data/Final_Risk_Oct27_Complete.csv"
    eval_ready_path = "data/Canada_Oct27_Normalized_READY.csv"

    logging.info("Loading modeling datasets for modality impact study...")
    df_train = pd.read_csv(train_data_path)
    df_eval_comp = pd.read_csv(eval_comp_path, low_memory=False)
    df_eval_ready = pd.read_csv(eval_ready_path)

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

    meta_cols = ["cell_id", "date", "status", "longitude", "latitude"]
    all_features = [c for c in df_train.columns if c not in meta_cols]

    modalities = get_feature_modalities(all_features)
    sat_feats = modalities["Satellite Earth Observation"]
    static_feats = modalities["Static Infrastructure"]
    wb_feats = modalities["Wild Bird Migration"]
    poultry_feats = modalities["Domestic Poultry Density"]
    climate_feats = modalities["Climate & Meteorology"]

    logging.info(f"Identified Modalities: Satellite ({len(sat_feats)}), Static ({len(static_feats)}), Wild Birds ({len(wb_feats)}), Poultry ({len(poultry_feats)}), Climate ({len(climate_feats)})")

    # Define Ablation Subsets
    ablation_subsets = {
        "Full Model (All Features)": all_features,
        "Without Satellite EO": [c for c in all_features if c not in sat_feats],
        "Without Static Infrastructure": [c for c in all_features if c not in static_feats],
        "Without Satellite & Static Data": [c for c in all_features if c not in sat_feats and c not in static_feats],
        "Satellite EO Only": sat_feats,
        "Static Infrastructure Only": static_feats,
        "Host & Wild Bird Only": poultry_feats + wb_feats,
        "Satellite + Static + Host (No Climate)": sat_feats + static_feats + poultry_feats + wb_feats,
        "Full Model (No Contagion)": [f for f in all_features if f not in ['log_dist_7d', 'log_dist_14d', 'log_dist_30d']]
    }

    # K-Means Spatial Blocks
    coords = df_train[["latitude", "longitude"]].values
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    blocks = kmeans.fit_predict(coords)

    # 1. Run Quantitative Ablation Study across 5 Spatial Folds
    logging.info("Executing 5-Fold Spatial CV Modality Ablations...")
    ablation_results_df = evaluate_modality_ablation(df_train, ablation_subsets, blocks)
    csv_save_path = os.path.join(output_dir, "feature_modality_ablation_summary.csv")
    ablation_results_df.to_csv(csv_save_path, index=False)
    logging.info(f"Saved Modality Ablation Summary Table to: {csv_save_path}")

    # 2. Figure 1: Ablation Waterfall / Bar Chart
    plot_ablation_waterfall(
        ablation_df=ablation_results_df,
        save_path=os.path.join(output_dir, "modality_ablation_performance_waterfall.png")
    )

    # 3. Figure 2: SHAP Partial Dependence Non-Linear Curves
    plot_shap_partial_dependence(
        df_train=df_train,
        all_features=all_features,
        target_col="status",
        save_path=os.path.join(output_dir, "satellite_static_shap_dependence_pdp.png")
    )

    # 4. Figure 3: Spatial Risk Delta Map across Canada
    prov_gdf = load_canada_provinces()
    pos_df = df_train[(df_train["date"] == "10/27/2025") & (df_train["status"] == 1)][["cell_id", "longitude", "latitude"]].drop_duplicates(subset=["cell_id"])
    points_14_gdf = gpd.GeoDataFrame(pos_df, geometry=gpd.points_from_xy(pos_df.longitude, pos_df.latitude), crs="EPSG:4326").to_crs(epsg=3978)

    generate_spatial_delta_map(
        df_train=df_train,
        df_eval=df_eval,
        all_features=all_features,
        satellite_features=sat_feats,
        prov_gdf=prov_gdf,
        points_14_gdf=points_14_gdf,
        save_path=os.path.join(output_dir, "satellite_spatial_delta_risk_map.png")
    )

    # 5. Figure 4: Surveillance Gain Comparison Curve
    plot_modality_surveillance_gain(
        df_train=df_train,
        blocks=blocks,
        feature_subsets=ablation_subsets,
        save_path=os.path.join(output_dir, "modality_surveillance_gain_comparison.png")
    )

    logging.info("=== Satellite and Static Data Impact Analysis Completed Successfully! ===")


if __name__ == "__main__":
    run_modality_analysis_pipeline()
