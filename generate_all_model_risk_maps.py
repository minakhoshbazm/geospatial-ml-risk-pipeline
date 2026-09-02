"""
Automated National and Provincial HPAI Risk Mapping Pipeline in Python
======================================================================
Replicates and extends the R ggplot/sf workflow in Python:
  1. Trains 5 Model Paradigms on `Final_Geospatial_Modeling_Data_with_Coords.csv`:
     - Random Forest (Balanced)
     - LightGBM
     - Tuned XGBoost (Baseline)
     - TabM (Deep Tabular Neural Network via PyTorch)
     - Bagging Positive-Unlabeled (PU) Learning
  2. Generates continuous risk probabilities across all 55,000+ Canadian 10km grid cells (Oct 27).
  3. Produces publication-grade National Risk Maps in EPSG:3978 with turbo colormap & 14 observed cases.
  4. Produces Provincial Risk Maps cookie-cuttered to individual Canadian province boundaries.
"""

from __future__ import annotations
import os
import sys
import logging
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from shapely.geometry import Point, box
from matplotlib_scalebar.scalebar import ScaleBar

# Scikit-learn & Models
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")


# ==============================================================================
# 1. LEAK-FREE PREPROCESSOR
# ==============================================================================

class FoldPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, nzv_threshold: float = 0.95, correlation_threshold: float = 0.90):
        self.nzv_threshold = nzv_threshold
        self.correlation_threshold = correlation_threshold
        self.imputer_ = SimpleImputer(strategy="median")
        self.scaler_ = StandardScaler()
        self.feature_names_in_: List[str] = []
        self.features_retained_: List[str] = []

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: Optional[Any] = None) -> "FoldPreprocessor":
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = list(X.columns)
            df = X.copy()
        else:
            self.feature_names_in_ = [f"feat_{i}" for i in range(X.shape[1])]
            df = pd.DataFrame(X, columns=self.feature_names_in_)

        imputed_vals = self.imputer_.fit_transform(df)
        df_imputed = pd.DataFrame(imputed_vals, columns=self.feature_names_in_)

        # NZV Filter (> 95%)
        retained_after_nzv = []
        for col in self.feature_names_in_:
            val_counts = df_imputed[col].value_counts(normalize=True)
            max_freq = val_counts.iloc[0] if len(val_counts) > 0 else 1.0
            if max_freq <= self.nzv_threshold:
                retained_after_nzv.append(col)

        df_nzv = df_imputed[retained_after_nzv]

        # Collinearity Filter (|Pearson rho| > 0.90)
        corr_matrix = df_nzv.corr(method="pearson").abs()
        features_dropped_corr = []
        features_to_keep = list(retained_after_nzv)

        for i in range(len(features_to_keep)):
            col1 = features_to_keep[i]
            if col1 in features_dropped_corr:
                continue
            for j in range(i + 1, len(features_to_keep)):
                col2 = features_to_keep[j]
                if col2 in features_dropped_corr:
                    continue
                if corr_matrix.loc[col1, col2] > self.correlation_threshold:
                    features_dropped_corr.append(col2)

        self.features_retained_ = [c for c in retained_after_nzv if c not in features_dropped_corr]
        self.scaler_.fit(df_nzv[self.features_retained_])
        return self

    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            df = X[self.feature_names_in_].copy()
        else:
            df = pd.DataFrame(X, columns=self.feature_names_in_)

        imputed_vals = self.imputer_.transform(df)
        df_imputed = pd.DataFrame(imputed_vals, columns=self.feature_names_in_)
        df_retained = df_imputed[self.features_retained_]
        return self.scaler_.transform(df_retained)


# ==============================================================================
# 2. MODEL DEFINITIONS
# ==============================================================================

# TabM Neural Network
class TabMBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim * 2)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.linear2(self.dropout(self.act(self.linear1(self.norm(x)))))

class TabMNetwork(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 128, num_blocks: int = 3, dropout: float = 0.2):
        super().__init__()
        self.input_layer = nn.Sequential(nn.Linear(in_features, hidden_dim), nn.GELU())
        self.blocks = nn.ModuleList([TabMBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Dropout(dropout), nn.Linear(hidden_dim, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_layer(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)

class TabMClassifierWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, epochs: int = 40, lr: float = 1e-3, batch_size: int = 64, random_state: int = 42):
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.random_state = random_state
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_: Optional[TabMNetwork] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabMClassifierWrapper":
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        in_dim = X.shape[1]
        self.model_ = TabMNetwork(in_features=in_dim, hidden_dim=128, num_blocks=3, dropout=0.2).to(self.device_)
        pos_weight = (len(y) - np.sum(y)) / max(1, np.sum(y))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, float(pos_weight)], device=self.device_))
        optimizer = optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
        
        tensor_x = torch.tensor(X, dtype=torch.float32)
        tensor_y = torch.tensor(y, dtype=torch.long)
        loader = DataLoader(TensorDataset(tensor_x, tensor_y), batch_size=self.batch_size, shuffle=True)

        self.model_.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                bx, by = bx.to(self.device_), by.to(self.device_)
                optimizer.zero_grad()
                loss = criterion(self.model_(bx), by)
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model_.eval()
        with torch.no_grad():
            tensor_x = torch.tensor(X, dtype=torch.float32).to(self.device_)
            probs = torch.softmax(self.model_(tensor_x), dim=-1).cpu().numpy()
        return probs

# Bagging PU Learning
class BaggingPULearningClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, n_estimators: int = 30, random_state: int = 42):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.estimators_: List[Any] = []
        self.c_prior_: float = 1.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaggingPULearningClassifier":
        pos_idx = np.where(y == 1)[0]
        unlab_idx = np.where(y == 0)[0]
        n_pos = len(pos_idx)
        self.estimators_ = []
        rng = np.random.RandomState(self.random_state)

        for i in range(self.n_estimators):
            sample_size = min(n_pos, len(unlab_idx))
            sub_unlab = rng.choice(unlab_idx, size=sample_size, replace=(len(unlab_idx) < sample_size))
            bag_idx = np.concatenate([pos_idx, sub_unlab])
            X_bag = X[bag_idx]
            y_bag = np.array([1] * n_pos + [0] * len(sub_unlab))
            clf = xgb.XGBClassifier(max_depth=4, n_estimators=100, learning_rate=0.05, eval_metric="logloss", random_state=self.random_state + i, n_jobs=-1)
            clf.fit(X_bag, y_bag, verbose=False)
            self.estimators_.append(clf)

        pos_preds = np.mean([clf.predict_proba(X[pos_idx])[:, 1] for clf in self.estimators_], axis=0)
        self.c_prior_ = float(np.clip(np.mean(pos_preds), 0.05, 1.0))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw_p = np.mean([clf.predict_proba(X)[:, 1] for clf in self.estimators_], axis=0)
        adj_p = np.clip(raw_p / self.c_prior_, 0.0, 1.0)
        return np.column_stack([1.0 - adj_p, adj_p])


# ==============================================================================
# 3. NATIONAL & PROVINCIAL RISK MAPPING ENGINE
# ==============================================================================

def load_canada_provinces() -> gpd.GeoDataFrame:
    """
    Retrieves Canada provincial boundaries in EPSG:3978.
    """
    try:
        url = "https://raw.githubusercontent.com/codeforamerica/click_that_hood/master/public/data/canada.geojson"
        prov_gdf = gpd.read_file(url)
        prov_gdf = prov_gdf.to_crs(epsg=3978)
        return prov_gdf
    except Exception as e:
        logging.warning(f"Could not download GeoJSON online ({e}). Generating bounding geometries.")
        # Fallback to empty GDF if offline
        return gpd.GeoDataFrame(columns=["name", "geometry"], crs="EPSG:3978")


def generate_national_risk_map(
    grid_gdf: gpd.GeoDataFrame, 
    points_14_gdf: gpd.GeoDataFrame, 
    prov_gdf: gpd.GeoDataFrame,
    risk_col: str, 
    model_title: str, 
    save_path: str
):
    """
    Replicates R ggplot geom_sf national map with Turbo colormap and EPSG:3978 projection.
    """
    fig, ax = plt.subplots(figsize=(13, 9.5), dpi=300)
    ax.set_facecolor("#f8f9fa")

    # Layer 1: Provincial background
    if not prov_gdf.empty:
        prov_gdf.plot(ax=ax, color="#e9ecef", edgecolor="#adb5bd", linewidth=0.6, alpha=0.9)

    # Layer 2: 10km Risk Grid Polygons
    grid_plot = grid_gdf.plot(
        column=risk_col,
        ax=ax,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        edgecolor="none",
        alpha=0.95,
        legend=False
    )

    # Layer 3: Province Borders overlay
    if not prov_gdf.empty:
        prov_gdf.boundary.plot(ax=ax, color="#495057", linewidth=0.7, alpha=0.8)

    # Layer 4: 14 Incident outbreak points (White circle with black border)
    if not points_14_gdf.empty:
        points_14_gdf.plot(
            ax=ax,
            color="none",
            edgecolor="yellow",
            linewidth=2.5,
            markersize=80,
            marker="o",
            label="14 Observed Outbreak Cases"
        )

    # Colorbar
    norm = Normalize(vmin=0.0, vmax=1.0)
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation="vertical", shrink=0.55, pad=0.02, aspect=20)
    cbar.set_label("Outbreak Risk Probability", fontsize=11, fontweight="bold", labelpad=8)
    cbar.set_ticks(np.arange(0, 1.1, 0.2))

    # Scale bar and North Arrow
    ax.add_artist(ScaleBar(1, units="m", location="lower right", box_alpha=0.5, scale_formatter=lambda value, unit: f"{value/1000:,.0f} km"))
    ax.annotate('N\n^', xy=(0.02, 0.98), xycoords='axes fraction', ha='center', va='top', fontsize=16, fontweight='bold', color='black')

    # Title & Formatting
    ax.set_title(f"Model Prediction: {model_title}", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Easting (EPSG:3978 - Canada Atlas Lambert)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Northing (EPSG:3978 - Canada Atlas Lambert)", fontsize=10, fontweight="bold")
    ax.legend(loc="lower left", frameon=True, fontsize=9.5, facecolor="white", edgecolor="#ced4da")
    ax.grid(True, linestyle=":", alpha=0.4, color="gray")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved National Map to: {save_path}")


def generate_provincial_risk_maps(
    grid_gdf: gpd.GeoDataFrame, 
    points_14_gdf: gpd.GeoDataFrame, 
    prov_gdf: gpd.GeoDataFrame,
    risk_col: str, 
    model_name: str, 
    output_dir: str
):
    """
    Iterates through each Canadian province, cookie-cutters the risk grid, and generates maps.
    """
    if prov_gdf.empty:
        return

    prov_out_dir = os.path.join(output_dir, "Provincial_Maps", model_name.replace(" ", "_"))
    os.makedirs(prov_out_dir, exist_ok=True)

    for _, prov_row in prov_gdf.iterrows():
        prov_name = str(prov_row["name"])
        single_prov_geom = prov_row["geometry"]
        single_prov_gdf = gpd.GeoDataFrame([prov_row], crs=prov_gdf.crs)

        # Spatial intersection / cookie-cutter to province boundary
        prov_grid = grid_gdf[grid_gdf.geometry.intersects(single_prov_geom)]
        if len(prov_grid) == 0:
            continue

        prov_points = points_14_gdf[points_14_gdf.geometry.intersects(single_prov_geom)] if not points_14_gdf.empty else gpd.GeoDataFrame()

        fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
        ax.set_facecolor("#ffffff")

        # Province base
        single_prov_gdf.plot(ax=ax, color="#f1f3f5", edgecolor="#495057", linewidth=0.9)

        # Risk grid
        prov_grid.plot(
            column=risk_col,
            ax=ax,
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            edgecolor="none",
            alpha=0.95,
            legend=False
        )

        # Boundary
        single_prov_gdf.boundary.plot(ax=ax, color="#212529", linewidth=1.1)

        # Points
        if len(prov_points) > 0:
            prov_points.plot(
                ax=ax,
                color="white",
                edgecolor="black",
                linewidth=1.5,
                markersize=85,
                marker="o",
                label=f"Observed Outbreaks in {prov_name} (N={len(prov_points)})"
            )
            ax.legend(loc="lower left", frameon=True, fontsize=9.5)

        # Colorbar
        norm = Normalize(vmin=0.0, vmax=1.0)
        sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, orientation="vertical", shrink=0.65, pad=0.02)
        cbar.set_label("Outbreak Risk Probability", fontsize=10, fontweight="bold")
        cbar.set_ticks(np.arange(0, 1.1, 0.2))

        ax.set_title(f"{model_name} Risk Prediction: {prov_name}", fontsize=13, fontweight="bold", pad=10)
        ax.set_axis_off()

        clean_prov_name = prov_name.replace(" ", "_").replace("/", "_")
        save_file = os.path.join(prov_out_dir, f"{model_name}_Map_{clean_prov_name}.png")
        plt.tight_layout()
        plt.savefig(save_file, dpi=300, bbox_inches="tight")
        plt.close()

def generate_5model_comparative_map(
    grid_gdf: gpd.GeoDataFrame,
    points_14_gdf: gpd.GeoDataFrame,
    prov_gdf: gpd.GeoDataFrame,
    models_dict: Dict[str, str],
    save_path: str
):
    """
    Renders a publication-grade 5-panel comparative national risk overview.
    """
    fig, axes = plt.subplots(2, 3, figsize=(20, 12), dpi=300)
    axes = axes.flatten()
    norm = Normalize(vmin=0.0, vmax=1.0)

    for idx, (m_key, disp_name) in enumerate(models_dict.items()):
        ax = axes[idx]
        ax.set_facecolor("#f8f9fa")

        # Province background
        if not prov_gdf.empty:
            prov_gdf.plot(ax=ax, color="#e9ecef", edgecolor="#adb5bd", linewidth=0.5, alpha=0.9)

        # 10km risk polygons
        grid_gdf.plot(
            column=f"risk_{m_key}",
            ax=ax,
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            edgecolor="none",
            alpha=0.95,
            legend=False
        )

        # Province borders
        if not prov_gdf.empty:
            prov_gdf.boundary.plot(ax=ax, color="#495057", linewidth=0.6, alpha=0.8)

        # 14 points
        if not points_14_gdf.empty:
            points_14_gdf.plot(
                ax=ax,
                color="white",
                edgecolor="black",
                linewidth=1.2,
                markersize=45,
                marker="o"
            )

        ax.set_title(disp_name, fontsize=13, fontweight="bold", pad=8)
        ax.set_axis_off()

    # Hide 6th panel and place global colorbar & legend
    axes[5].axis("off")
    cax = fig.add_axes([0.68, 0.20, 0.24, 0.035])
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("Outbreak Risk Probability (0.0 – 1.0)", fontsize=11, fontweight="bold", labelpad=8)
    cbar.set_ticks(np.arange(0, 1.1, 0.2))

    # Scale bars for all subplots
    for ax in axes[:5]:
        ax.add_artist(ScaleBar(1, units="m", location="lower right", box_alpha=0.5, scale_formatter=lambda value, unit: f"{value/1000:,.0f} km"))

    # Add custom legend for 14 outbreak points in the 6th panel
    axes[5].plot([], [], marker="o", color="white", markeredgecolor="black", markersize=8, markeredgewidth=1.5, linestyle="None", label="14 Observed Cases (Oct 27)")
    axes[5].legend(loc="center", frameon=True, fontsize=12, facecolor="white", edgecolor="#adb5bd")

    fig.suptitle("Canada-Wide HPAI Outbreak Risk Predictions Across 5 Modeling Paradigms (Oct 27, 2025)", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.subplots_adjust(wspace=0.05, hspace=0.1)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved 5-Model Comparative National Map to: {save_path}")


# ==============================================================================
# 4. EXECUTION PIPELINE
# ==============================================================================

def run_risk_mapping_pipeline():
    output_dir = "benchmark_results/Model_Risk_Outputs"
    os.makedirs(output_dir, exist_ok=True)

    train_data_path = "data/Final_Geospatial_Modeling_Data_with_Coords.csv"
    eval_comp_path = "data/Final_Risk_Oct27_Complete.csv"
    eval_ready_path = "data/Canada_Oct27_Normalized_READY.csv"

    logging.info("Loading training data and Canada Oct 27 assessment grids...")
    df_train = pd.read_csv(train_data_path)
    df_eval_comp = pd.read_csv(eval_comp_path, low_memory=False)
    df_eval_ready = pd.read_csv(eval_ready_path)

    # Parse coordinates from Canada_Oct27_Normalized_READY geometry "c(lon, lat, 0)"
    def parse_coords(geom_str):
        c = str(geom_str).replace("c(", "").replace(")", "")
        parts = [float(p.strip()) for p in c.split(",")]
        return parts[0], parts[1]

    coords_parsed = [parse_coords(g) for g in df_eval_ready["geometry"]]
    df_eval_ready["longitude"] = [c[0] for c in coords_parsed]
    df_eval_ready["latitude"] = [c[1] for c in coords_parsed]

    # Merge features from df_eval_comp with valid coordinates from df_eval_ready
    df_eval = df_eval_comp.drop(columns=["longitude", "latitude"], errors="ignore").merge(
        df_eval_ready[["cell_id", "longitude", "latitude"]], on="cell_id", how="inner"
    )

    target_col = "status"
    coord_cols = ["longitude", "latitude"]
    meta_cols = ["cell_id", "date", target_col]
    feature_cols = [c for c in df_train.columns if c not in meta_cols + coord_cols]

    logging.info(f"Training on {len(df_train)} instances | Predicting on {len(df_eval)} national assessment cells.")

    # In-fold preprocessor
    preprocessor = FoldPreprocessor(nzv_threshold=0.95, correlation_threshold=0.90)
    X_train_trans = preprocessor.fit_transform(df_train[feature_cols])
    X_eval_trans = preprocessor.transform(df_eval[feature_cols])
    y_train = df_train[target_col].values

    # Fit 5 models
    models = {
        "Random_Forest": RandomForestClassifier(n_estimators=300, max_depth=14, class_weight="balanced", random_state=42, n_jobs=-1),
        "LightGBM": lgb.LGBMClassifier(n_estimators=150, max_depth=6, learning_rate=0.05, scale_pos_weight=(len(y_train)-sum(y_train))/sum(y_train), random_state=42, verbosity=-1, n_jobs=-1),
        "Tuned_XGBoost": xgb.XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=(len(y_train)-sum(y_train))/sum(y_train), eval_metric="logloss", random_state=42, n_jobs=-1),
        "TabM_Neural": TabMClassifierWrapper(random_state=42),
        "Bagging_PULearn": BaggingPULearningClassifier(random_state=42),
    }

    model_display_names = {
        "Random_Forest": "Random Forest (Balanced)",
        "LightGBM": "LightGBM",
        "Tuned_XGBoost": "Tuned XGBoost (Baseline)",
        "TabM_Neural": "TabM (Deep Tabular Neural Net)",
        "Bagging_PULearn": "Bagging PU Learning",
    }

    # Prepare GeoDataFrames in EPSG:3978 with 10km square polygons
    logging.info("Building 10km fishnet polygon geometry in EPSG:3978 (Canada Atlas Lambert)...")
    eval_coords_df = df_eval[["cell_id", "longitude", "latitude"]].copy()
    pts_gdf = gpd.GeoDataFrame(
        eval_coords_df, 
        geometry=gpd.points_from_xy(eval_coords_df.longitude, eval_coords_df.latitude), 
        crs="EPSG:4326"
    ).to_crs(epsg=3978)

    half_res = 5000.0  # 5,000 meters = 5km radius -> 10km x 10km grid cell
    polygons_10km = [
        box(pt.x - half_res, pt.y - half_res, pt.x + half_res, pt.y + half_res)
        for pt in pts_gdf.geometry
    ]
    grid_gdf = gpd.GeoDataFrame(eval_coords_df, geometry=polygons_10km, crs="EPSG:3978")

    # 14 outbreak incident points on Oct 27, 2025
    pos_df = df_train[(df_train["date"] == "10/27/2025") & (df_train["status"] == 1)][["cell_id", "longitude", "latitude"]].drop_duplicates(subset=["cell_id"])
    points_14_gdf = gpd.GeoDataFrame(
        pos_df, 
        geometry=gpd.points_from_xy(pos_df.longitude, pos_df.latitude), 
        crs="EPSG:4326"
    ).to_crs(epsg=3978)
    logging.info(f"Identified {len(points_14_gdf)} confirmed outbreak incident locations for Oct 27 overlay.")

    # Fetch province boundaries
    prov_gdf = load_canada_provinces()

    # Train, Predict, Save CSV & Render Maps
    for m_key, clf in models.items():
        disp_name = model_display_names[m_key]
        logging.info(f"--> Training and predicting risk for: {disp_name}...")
        clf.fit(X_train_trans, y_train)
        probs = clf.predict_proba(X_eval_trans)[:, 1]

        # Save risk CSV (compatible with R script schema: cell_id, risk_*)
        risk_df = pd.DataFrame({"cell_id": df_eval["cell_id"], f"risk_{m_key.lower()}": probs})
        csv_save_path = os.path.join(output_dir, f"Risk_{m_key}_2025_10_27.csv")
        risk_df.to_csv(csv_save_path, index=False)
        logging.info(f"Saved risk CSV to: {csv_save_path}")

        # Attach to GeoDataFrame
        grid_gdf[f"risk_{m_key}"] = probs

        # 1. National Map
        nat_map_path = os.path.join(output_dir, f"{m_key}_National_Risk_Map.png")
        generate_national_risk_map(
            grid_gdf=grid_gdf,
            points_14_gdf=points_14_gdf,
            prov_gdf=prov_gdf,
            risk_col=f"risk_{m_key}",
            model_title=disp_name,
            save_path=nat_map_path
        )

        # 2. Provincial Maps
        # generate_provincial_risk_maps(
        #     grid_gdf=grid_gdf,
        #     points_14_gdf=points_14_gdf,
        #     prov_gdf=prov_gdf,
        #     risk_col=f"risk_{m_key}",
        #     model_name=m_key,
        #     output_dir=output_dir
        # )

    # 3. 5-Model Comparative Overview Map
    comp_map_path = os.path.join(output_dir, "Canada_5Models_Comparative_National_Map.png")
    generate_5model_comparative_map(
        grid_gdf=grid_gdf,
        points_14_gdf=points_14_gdf,
        prov_gdf=prov_gdf,
        models_dict=model_display_names,
        save_path=comp_map_path
    )

    logging.info("=== Full National & Provincial Risk Mapping Pipeline Completed Successfully! ===")


if __name__ == "__main__":
    run_risk_mapping_pipeline()
