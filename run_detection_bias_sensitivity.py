import os
import sys
import logging
import warnings
import numpy as np
import pandas as pd
from typing import Tuple

from sklearn.cluster import KMeans
from sklearn.model_selection import LeaveOneGroupOut
import xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score

from benchmark_5models_spatial_cv import FoldPreprocessor, haversine_distances, evaluate_predictions

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")

def run_detection_bias_ablation(data_path: str, output_dir: str = "benchmark_results"):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(data_path)
    
    target_col = "status"
    coord_cols = ["longitude", "latitude"]
    meta_cols = ["cell_id", "date", target_col]
    feature_cols = [c for c in df.columns if c not in meta_cols + coord_cols]

    # Wind direction transformation (P2.9)
    wind_cols = [c for c in feature_cols if 'wind_dir_deg' in c]
    for c in wind_cols:
        df[c + '_sin'] = np.sin(np.radians(df[c]))
        df[c + '_cos'] = np.cos(np.radians(df[c]))
        feature_cols.extend([c + '_sin', c + '_cos'])
        feature_cols.remove(c)
        df.drop(columns=[c], inplace=True)
        
    # Spatial K-Means
    coords = df[coord_cols].values
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    df["_spatial_block"] = kmeans.fit_predict(coords)

    # Calculate Sample Weights (Detection Bias Proxy)
    # We weight controls higher if they are in highly accessible/poultry dense areas.
    # We want to see if removing the "easy" low-poultry/remote controls ruins performance.
    # Cases always weight 1.
    df["detection_proxy"] = df["log10_ch_10km"] * df["road_dens_10km"]
    # Normalize proxy 0-1
    proxy_min, proxy_max = df["detection_proxy"].min(), df["detection_proxy"].max()
    df["norm_proxy"] = (df["detection_proxy"] - proxy_min) / (proxy_max - proxy_min + 1e-8)
    
    # Weight Controls by Proxy + 0.1 (baseline), Cases = 1
    df["sample_weight"] = np.where(df["status"] == 1, 1.0, df["norm_proxy"] + 0.1)
    
    # Standard weighting (Unweighted controls)
    df["standard_weight"] = np.where(df["status"] == 1, 1.0, 1.0)

    logo = LeaveOneGroupOut()
    
    results = []
    
    for scenario, weight_col in [("Baseline (Unweighted Controls)", "standard_weight"), ("Detection-Bias Weighted Controls", "sample_weight")]:
        logging.info(f"Running Scenario: {scenario}")
        
        fold_aucs, fold_praucs, fold_briers, fold_f1s, fold_top10s = [], [], [], [], []
        
        for fold_idx, (train_idx, test_idx) in enumerate(logo.split(df, groups=df["_spatial_block"])):
            train_sub = df.iloc[train_idx].copy()
            test_sub = df.iloc[test_idx].copy()
            
            # Spatial Buffer
            train_coords = np.radians(train_sub[["latitude", "longitude"]].values)
            test_coords = np.radians(test_sub[["latitude", "longitude"]].values)
            dist_matrix_km = haversine_distances(train_coords, test_coords) * 6371.0
            min_dist_to_test = np.min(dist_matrix_km, axis=1)
            valid_train_mask = min_dist_to_test >= 50.0
            train_sub = train_sub.iloc[valid_train_mask].copy()
            
            y_train, y_test = train_sub[target_col].values, test_sub[target_col].values
            w_train = train_sub[weight_col].values
            
            if np.sum(y_test) == 0:
                continue

            preprocessor = FoldPreprocessor(nzv_threshold=0.95, correlation_threshold=0.90)
            X_train_trans = preprocessor.fit_transform(train_sub[feature_cols])
            X_test_trans = preprocessor.transform(test_sub[feature_cols])

            # Tuned XGBoost implementation inline with sample weights support
            pos_w = (np.sum(w_train[y_train==0]) / np.sum(w_train[y_train==1])) if np.sum(w_train[y_train==1]) > 0 else 1.0
            clf = xgb.XGBClassifier(
                n_estimators=100, max_depth=5, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_w, 
                eval_metric="logloss", random_state=42, n_jobs=-1
            )
            # XGBoost accepts sample_weight
            clf.fit(X_train_trans, y_train, sample_weight=w_train)
            
            y_prob = clf.predict_proba(X_test_trans)[:, 1]
            metrics = evaluate_predictions(y_test, y_prob)
            
            fold_aucs.append(metrics["Spatial AUC-ROC"])
            fold_praucs.append(metrics["Spatial PR-AUC"])
            fold_briers.append(metrics["Brier Score"])
            fold_f1s.append(metrics["F1-Score"])
            fold_top10s.append(metrics["Capture @ Top 10%"])
            
        results.append({
            "Scenario": scenario,
            "Spatial_PR_AUC": np.mean(fold_praucs),
            "Spatial_ROC_AUC": np.mean(fold_aucs),
            "Brier_Score": np.mean(fold_briers),
            "F1_Score": np.mean(fold_f1s),
            "Capture_Top_10": np.mean(fold_top10s)
        })
        
    df_res = pd.DataFrame(results)
    csv_path = os.path.join(output_dir, "detection_bias_sensitivity_summary.csv")
    df_res.to_csv(csv_path, index=False)
    logging.info(f"Saved Detection Bias Sensitivity to {csv_path}")
    print(df_res.to_string())

if __name__ == "__main__":
    run_detection_bias_ablation("data/Final_Geospatial_Modeling_Data_with_Coords.csv")
