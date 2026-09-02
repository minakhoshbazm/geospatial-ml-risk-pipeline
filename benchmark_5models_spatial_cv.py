"""
Comprehensive 5-Model Spatial Cross-Validation Benchmark for Canadian HPAI Risk
================================================================================
Models Benchmarked:
  1. Random Forest (RF) - Balanced
  2. LightGBM (LGBM)
  3. Tuned XGBoost (XGB)
  4. TabM (Deep Tabular Neural Network via PyTorch)
  5. Bagging Positive-Unlabeled (PU) Learning with Elkan-Noto Prior

Pipeline:
  - Custom Scikit-Learn `FoldPreprocessor` (Median Imputer -> NZV > 95% -> Corr > 0.90 -> StandardScaler)
  - 5-Fold Leave-One-Group-Out Spatial Cross-Validation (K-Means on coordinates)
  - Strict zero data leakage
  - 3 Publication-grade figures with layout constraints & external legends
"""

from __future__ import annotations
import os
import sys
import logging
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import optuna
from sklearn.metrics.pairwise import haversine_distances

# Scikit-learn Ecosystem
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_curve,
    precision_recall_curve,
)

# Tree & Deep Tabular Models
import xgboost as xgb
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")


# ==============================================================================
# 1. MANDATORY LEAK-FREE IN-FOLD PREPROCESSOR
# ==============================================================================

class FoldPreprocessor(BaseEstimator, TransformerMixin):
    """
    Custom in-fold preprocessor fitted strictly on the training fold:
      1. Median Imputation
      2. Near-Zero Variance (NZV) Removal (> 95% single-value frequency)
      3. Collinearity Filtering (|Pearson rho| > 0.90)
      4. Feature Standardization (Z-score StandardScaler)
    """

    def __init__(self, nzv_threshold: float = 0.95, correlation_threshold: float = 0.90):
        self.nzv_threshold = nzv_threshold
        self.correlation_threshold = correlation_threshold
        
        self.imputer_ = SimpleImputer(strategy="median")
        self.scaler_ = StandardScaler()
        
        self.feature_names_in_: List[str] = []
        self.features_retained_: List[str] = []
        self.features_dropped_nzv_: List[str] = []
        self.features_dropped_corr_: List[str] = []

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: Optional[Any] = None) -> "FoldPreprocessor":
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = list(X.columns)
            df = X.copy()
        else:
            self.feature_names_in_ = [f"feat_{i}" for i in range(X.shape[1])]
            df = pd.DataFrame(X, columns=self.feature_names_in_)

        # Step 1: Median Imputation
        imputed_vals = self.imputer_.fit_transform(df)
        df_imputed = pd.DataFrame(imputed_vals, columns=self.feature_names_in_)

        # Step 2: Near-Zero Variance (NZV) Filter
        retained_after_nzv = []
        self.features_dropped_nzv_ = []
        for col in self.feature_names_in_:
            val_counts = df_imputed[col].value_counts(normalize=True)
            max_freq = val_counts.iloc[0] if len(val_counts) > 0 else 1.0
            if max_freq > self.nzv_threshold:
                self.features_dropped_nzv_.append(col)
            else:
                retained_after_nzv.append(col)

        df_nzv = df_imputed[retained_after_nzv]

        # Step 3: Collinearity Filter (|Pearson rho| > 0.90)
        corr_matrix = df_nzv.corr(method="pearson").abs()
        self.features_dropped_corr_ = []
        features_to_keep = list(retained_after_nzv)

        for i in range(len(features_to_keep)):
            col1 = features_to_keep[i]
            if col1 in self.features_dropped_corr_:
                continue
            for j in range(i + 1, len(features_to_keep)):
                col2 = features_to_keep[j]
                if col2 in self.features_dropped_corr_:
                    continue
                if corr_matrix.loc[col1, col2] > self.correlation_threshold:
                    self.features_dropped_corr_.append(col2)

        self.features_retained_ = [c for c in retained_after_nzv if c not in self.features_dropped_corr_]

        # Step 4: Standardization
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
# 2. MODEL WRAPPERS (5 ARCHITECTURES)
# ==============================================================================

# 1. Random Forest (Balanced)
class RandomForestModelWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, n_estimators: int = 300, max_depth: int = 14, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.model_: Optional[RandomForestClassifier] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestModelWrapper":
        self.model_ = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.model_.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(X)


# 2. LightGBM Classifier
class LightGBMModelWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, n_estimators: int = 150, max_depth: int = 6, learning_rate: float = 0.05, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.model_: Optional[lgb.LGBMClassifier] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LightGBMModelWrapper":
        scale_pos = (len(y) - np.sum(y)) / max(1, np.sum(y))
        self.model_ = lgb.LGBMClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            scale_pos_weight=scale_pos,
            random_state=self.random_state,
            verbosity=-1,
            n_jobs=-1,
        )
        self.model_.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(X)


# 3. Tuned XGBoost Classifier
class TunedXGBoostModelWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, n_trials: int = 15, random_state: int = 42):
        self.n_trials = n_trials
        self.random_state = random_state
        self.model_: Optional[xgb.XGBClassifier] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TunedXGBoostModelWrapper":
        scale_pos = (len(y) - np.sum(y)) / max(1, np.sum(y))
        
        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 50, 300),
                "max_depth": trial.suggest_int("max_depth", 3, 9),
                "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "scale_pos_weight": scale_pos,
                "eval_metric": "logloss",
                "random_state": self.random_state,
                "n_jobs": -1,
                "verbosity": 0
            }
            # Fast internal CV or just train/val split could be done, but for brevity and speed in this nested context
            # we just do a simple 80/20 train/val split
            from sklearn.model_selection import train_test_split
            X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=self.random_state, stratify=y)
            m = xgb.XGBClassifier(**params)
            m.fit(X_tr, y_tr, verbose=False)
            preds = m.predict_proba(X_val)[:, 1]
            from sklearn.metrics import average_precision_score
            return average_precision_score(y_val, preds)
            
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=self.n_trials)
        
        best_params = study.best_params
        best_params["scale_pos_weight"] = scale_pos
        best_params["eval_metric"] = "logloss"
        best_params["random_state"] = self.random_state
        best_params["n_jobs"] = -1
        best_params["verbosity"] = 0
        
        self.model_ = xgb.XGBClassifier(**best_params)
        self.model_.fit(X, y, verbose=False)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(X)


# 4. TabM (Deep Tabular Neural Net via PyTorch)
class TabMBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim * 2)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.norm(x)
        x = self.linear1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return res + x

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
    def __init__(self, n_trials: int = 5, random_state: int = 42):
        self.n_trials = n_trials
        self.random_state = random_state
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_: Optional[TabMNetwork] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabMClassifierWrapper":
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        pos_weight = (len(y) - np.sum(y)) / max(1, np.sum(y))
        in_dim = X.shape[1]

        def objective(trial):
            lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
            epochs = trial.suggest_int("epochs", 20, 50)
            hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128])
            
            from sklearn.model_selection import train_test_split
            X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=self.random_state, stratify=y)
            
            m = TabMNetwork(in_features=in_dim, hidden_dim=hidden_dim, num_blocks=3, dropout=0.2).to(self.device_)
            criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, float(pos_weight)], device=self.device_))
            optimizer = optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
            
            tensor_x = torch.tensor(X_tr, dtype=torch.float32)
            tensor_y = torch.tensor(y_tr, dtype=torch.long)
            loader = DataLoader(TensorDataset(tensor_x, tensor_y), batch_size=64, shuffle=True)
            
            m.train()
            for _ in range(epochs):
                for bx, by in loader:
                    bx, by = bx.to(self.device_), by.to(self.device_)
                    optimizer.zero_grad()
                    loss = criterion(m(bx), by)
                    loss.backward()
                    optimizer.step()
            
            m.eval()
            with torch.no_grad():
                val_logits = m(torch.tensor(X_val, dtype=torch.float32).to(self.device_))
                val_probs = torch.softmax(val_logits, dim=-1).cpu().numpy()[:, 1]
            from sklearn.metrics import average_precision_score
            return average_precision_score(y_val, val_probs)

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=self.n_trials)
        
        best_lr = study.best_params["lr"]
        best_epochs = study.best_params["epochs"]
        best_hidden = study.best_params["hidden_dim"]

        self.model_ = TabMNetwork(in_features=in_dim, hidden_dim=best_hidden, num_blocks=3, dropout=0.2).to(self.device_)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, float(pos_weight)], device=self.device_))
        optimizer = optim.AdamW(self.model_.parameters(), lr=best_lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=best_epochs)

        tensor_x = torch.tensor(X, dtype=torch.float32)
        tensor_y = torch.tensor(y, dtype=torch.long)
        loader = DataLoader(TensorDataset(tensor_x, tensor_y), batch_size=64, shuffle=True)

        self.model_.train()
        for _ in range(best_epochs):
            for bx, by in loader:
                bx, by = bx.to(self.device_), by.to(self.device_)
                optimizer.zero_grad()
                logits = self.model_(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
            scheduler.step()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model_.eval()
        with torch.no_grad():
            tensor_x = torch.tensor(X, dtype=torch.float32).to(self.device_)
            logits = self.model_(tensor_x)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return probs


# 5. Bagging Positive-Unlabeled (PU) Learning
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
            sub_unlab_idx = rng.choice(unlab_idx, size=n_pos, replace=False)
            bag_idx = np.concatenate([pos_idx, sub_unlab_idx])
            
            X_bag = X[bag_idx]
            y_bag = np.array([1] * n_pos + [0] * n_pos)

            clf = xgb.XGBClassifier(
                max_depth=4,
                n_estimators=100,
                learning_rate=0.05,
                eval_metric="logloss",
                random_state=self.random_state + i,
                n_jobs=-1
            )
            clf.fit(X_bag, y_bag, verbose=False)
            self.estimators_.append(clf)

        # Estimate Elkan-Noto label frequency c = P(s=1|y=1) on positive points
        pos_preds = np.mean([clf.predict_proba(X[pos_idx])[:, 1] for clf in self.estimators_], axis=0)
        self.c_prior_ = float(np.clip(np.mean(pos_preds), 0.05, 1.0))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw_p = np.mean([clf.predict_proba(X)[:, 1] for clf in self.estimators_], axis=0)
        adj_p = np.clip(raw_p / self.c_prior_, 0.0, 1.0)
        return np.column_stack([1.0 - adj_p, adj_p])


# ==============================================================================
# 3. SPATIAL EVALUATION METRICS
# ==============================================================================

def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    auc_roc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    f1 = f1_score(y_true, (y_prob >= 0.5).astype(int))

    def compute_ci(metric_fn, y_t, y_p, n_boot=200):
        np.random.seed(42)
        scores = []
        for _ in range(n_boot):
            idx = np.random.choice(len(y_t), len(y_t), replace=True)
            if len(np.unique(y_t[idx])) < 2: continue
            scores.append(metric_fn(y_t[idx], y_p[idx]))
        return np.percentile(scores, [2.5, 97.5]) if scores else (0.0, 0.0)

    auc_ci = compute_ci(roc_auc_score, y_true, y_prob)
    pr_ci = compute_ci(average_precision_score, y_true, y_prob)
    brier_ci = compute_ci(brier_score_loss, y_true, y_prob)

    # Sensitivity strictly bounded at 90% Specificity (FPR <= 0.10)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    idx_90 = np.where(fpr <= 0.10)[0]
    sens_90 = tpr[idx_90[-1]] if len(idx_90) > 0 else 0.0

    # Capture @ Top 10%
    n_top_10 = max(1, int(0.10 * len(y_prob)))
    top_10_idx = np.argsort(y_prob)[-n_top_10:]
    capture_top10 = np.sum(y_true[top_10_idx]) / np.sum(y_true)

    return {
        "Spatial AUC-ROC": auc_roc,
        "Spatial PR-AUC": pr_auc,
        "Brier Score": brier,
        "F1-Score": f1,
        "Sensitivity @ 90% Spec": sens_90,
        "Capture @ Top 10%": capture_top10,
        "AUC_CI_lower": auc_ci[0], "AUC_CI_upper": auc_ci[1],
        "PR_CI_lower": pr_ci[0], "PR_CI_upper": pr_ci[1],
        "Brier_CI_lower": brier_ci[0], "Brier_CI_upper": brier_ci[1],
    }


# ==============================================================================
# 4. PUBLICATION-READY VISUALIZATION SUITE
# ==============================================================================

def generate_publication_plots(
    fold_metrics_df: pd.DataFrame, 
    raw_predictions: Dict[str, Dict[str, List[np.ndarray]]],
    output_dir: str = "benchmark_results"
):
    """
    Renders the three required publication-ready figures conforming to visual layout rules.
    """
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    os.makedirs(output_dir, exist_ok=True)
    palette = sns.color_palette("tab10", n_colors=len(raw_predictions))

    # --------------------------------------------------------------------------
    # FIGURE 1: Metric Comparison Bar Chart (ROC-AUC, PR-AUC, F1-Score)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    
    # Prepare plotting dataframe
    bar_data = []
    for model_name, metrics in fold_metrics_df.groupby("Model"):
        bar_data.append({"Model": model_name, "Metric": "Spatial AUC-ROC", "Score": metrics["Spatial AUC-ROC"].mean(), "Std": metrics["Spatial AUC-ROC"].std()})
        bar_data.append({"Model": model_name, "Metric": "Spatial PR-AUC", "Score": metrics["Spatial PR-AUC"].mean(), "Std": metrics["Spatial PR-AUC"].std()})
        bar_data.append({"Model": model_name, "Metric": "F1-Score", "Score": metrics["F1-Score"].mean(), "Std": metrics["F1-Score"].std()})
    
    plot_df = pd.DataFrame(bar_data)
    
    sns.barplot(
        data=plot_df, 
        x="Metric", 
        y="Score", 
        hue="Model", 
        palette="viridis", 
        ax=ax,
        edgecolor="black",
        linewidth=0.8
    )
    
    ax.set_title("Canadian HPAI Outbreak Risk — 5-Model Spatial Performance Benchmark", fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Epidemiological Evaluation Metric", fontsize=11, fontweight="bold")
    ax.set_ylabel("Out-of-Region Cross-Validation Score", fontsize=11, fontweight="bold")
    ax.set_ylim(0.70, 1.02)
    
    # Legend strictly placed outside plot area
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", frameon=True, fontsize=10, title="Architecture")
    plt.tight_layout(pad=2.0)
    bar_path = os.path.join(output_dir, "model_comparison_bar.png")
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved Figure 1 (Bar Chart) to: {bar_path}")

    # --------------------------------------------------------------------------
    # FIGURE 2: Cross-Fold Average Spatial ROC Curves
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    
    mean_fpr = np.linspace(0, 1, 200)
    
    for (model_name, data), color in zip(raw_predictions.items(), palette):
        tprs = []
        aucs = []
        for y_test, y_prob in zip(data["y_true"], data["y_prob"]):
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            tpr_interp = np.interp(mean_fpr, fpr, tpr)
            tpr_interp[0] = 0.0
            tprs.append(tpr_interp)
            aucs.append(roc_auc_score(y_test, y_prob))
        
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        mean_auc = np.mean(aucs)
        std_auc = np.std(aucs)
        
        ax.plot(
            mean_fpr, 
            mean_tpr, 
            color=color, 
            lw=2.2, 
            label=f"{model_name} (AUC = {mean_auc:.3f} ± {std_auc:.3f})"
        )
    
    ax.plot([0, 1], [0, 1], linestyle="--", lw=1.8, color="black", alpha=0.7, label="Chance Level (0.50)")
    ax.set_title("Cross-Fold Average Spatial ROC Curves (Canadian HPAI)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11, fontweight="bold")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", frameon=True, fontsize=9.5)
    plt.tight_layout(pad=2.0)
    roc_path = os.path.join(output_dir, "crossfold_spatial_roc_curves.png")
    plt.savefig(roc_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved Figure 2 (ROC Curves) to: {roc_path}")

    # --------------------------------------------------------------------------
    # FIGURE 3: Cross-Fold Average Spatial PR Curves
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    
    mean_recall = np.linspace(0, 1, 200)
    all_y_true = np.concatenate([np.concatenate(v["y_true"]) for v in raw_predictions.values()])
    baseline_prev = np.mean(all_y_true)
    
    for (model_name, data), color in zip(raw_predictions.items(), palette):
        precs = []
        aps = []
        for y_test, y_prob in zip(data["y_true"], data["y_prob"]):
            prec, rec, _ = precision_recall_curve(y_test, y_prob)
            # Reverse for monotonic interpolation over recall
            prec_interp = np.interp(mean_recall, rec[::-1], prec[::-1])
            precs.append(prec_interp)
            aps.append(average_precision_score(y_test, y_prob))
        
        mean_prec = np.mean(precs, axis=0)
        mean_ap = np.mean(aps)
        std_ap = np.std(aps)
        
        ax.plot(
            mean_recall, 
            mean_prec, 
            color=color, 
            lw=2.2, 
            label=f"{model_name} (PR-AUC = {mean_ap:.3f} ± {std_ap:.3f})"
        )
        
    ax.plot([0, 1], [baseline_prev, baseline_prev], linestyle="--", lw=1.8, color="black", alpha=0.7, label=f"Baseline Prevalence ({baseline_prev:.2f})")
    ax.set_title("Cross-Fold Average Spatial PR Curves (Canadian HPAI)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Recall (Sensitivity)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Precision (Positive Predictive Value)", fontsize=11, fontweight="bold")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", frameon=True, fontsize=9.5)
    plt.tight_layout(pad=2.0)
    pr_path = os.path.join(output_dir, "crossfold_spatial_pr_curves.png")
    plt.savefig(pr_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"Saved Figure 3 (PR Curves) to: {pr_path}")


# ==============================================================================
# 5. BENCHMARK EXECUTION PIPELINE
# ==============================================================================

def run_5model_spatial_benchmark(
    data_path: str, 
    n_spatial_clusters: int = 5, 
    output_dir: str = "benchmark_results"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(data_path)
    
    target_col = "status"
    coord_cols = ["longitude", "latitude"]
    meta_cols = ["cell_id", "date", target_col]
    feature_cols = [c for c in df.columns if c not in meta_cols + coord_cols]

    # Generate 5 discrete geographic blocks via K-Means on spatial coordinates
    coords = df[coord_cols].values
    kmeans = KMeans(n_clusters=n_spatial_clusters, random_state=42, n_init=10)
    df["_spatial_block"] = kmeans.fit_predict(coords)

    # --- P2.9: Wind Direction Encoding ---
    wind_cols = [c for c in feature_cols if 'wind_dir_deg' in c]
    for c in wind_cols:
        df[c + '_sin'] = np.sin(np.radians(df[c]))
        df[c + '_cos'] = np.cos(np.radians(df[c]))
        feature_cols.extend([c + '_sin', c + '_cos'])
        feature_cols.remove(c)
        df.drop(columns=[c], inplace=True)
    # -------------------------------------

    logging.info(f"Initialized {n_spatial_clusters} Geographic Clusters for Leave-One-Group-Out CV.")

    logo = LeaveOneGroupOut()
    
    models = {
        "Random Forest (Balanced)": lambda: RandomForestModelWrapper(random_state=42),
        "LightGBM": lambda: LightGBMModelWrapper(random_state=42),
        "Tuned XGBoost (Baseline)": lambda: TunedXGBoostModelWrapper(random_state=42),
        "TabM (Deep Tabular Neural Net)": lambda: TabMClassifierWrapper(random_state=42),
        "Bagging PU Learning": lambda: BaggingPULearningClassifier(random_state=42),
    }

    fold_metrics_records = []
    raw_predictions: Dict[str, Dict[str, List[np.ndarray]]] = {
        m: {"y_true": [], "y_prob": []} for m in models
    }

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(df, groups=df["_spatial_block"])):
        train_sub = df.iloc[train_idx].copy()
        test_sub = df.iloc[test_idx].copy()
        
        # --- Spatial Exclusion Buffer (P1.1) ---
        # Convert coords to radians
        train_coords = np.radians(train_sub[["latitude", "longitude"]].values)
        test_coords = np.radians(test_sub[["latitude", "longitude"]].values)
        # Pairwise distance in radians
        dist_matrix_rad = haversine_distances(train_coords, test_coords)
        dist_matrix_km = dist_matrix_rad * 6371.0
        # Find minimum distance to any test point for each training point
        min_dist_to_test = np.min(dist_matrix_km, axis=1)
        valid_train_mask = min_dist_to_test >= 50.0
        train_sub = train_sub.iloc[valid_train_mask].copy()
        # ----------------------------------------
        
        y_train, y_test = train_sub[target_col].values, test_sub[target_col].values

        if np.sum(y_test) == 0:
            continue

        # In-Fold Preprocessing: Fit strictly on train, transform test
        preprocessor = FoldPreprocessor(nzv_threshold=0.95, correlation_threshold=0.90)
        X_train_trans = preprocessor.fit_transform(train_sub[feature_cols])
        X_test_trans = preprocessor.transform(test_sub[feature_cols])

        logging.info(
            f"[Fold {fold_idx + 1}/{n_spatial_clusters}] Train N={len(train_sub)} (Pos: {np.sum(y_train)}), "
            f"Test N={len(test_sub)} (Pos: {np.sum(y_test)}) | Features: {len(feature_cols)} -> {X_train_trans.shape[1]} non-redundant"
        )

        # P2.4: Log retained features
        with open(os.path.join(output_dir, f"retained_features_fold{fold_idx+1}.txt"), "w") as f:
            f.write("\n".join(preprocessor.features_retained_))

        for model_name, model_fn in models.items():
            clf = model_fn()
            clf.fit(X_train_trans, y_train)
            probs = clf.predict_proba(X_test_trans)[:, 1]
            metrics = evaluate_predictions(y_test, probs)
            
            rec = {"Model": model_name, "Fold": fold_idx + 1, **metrics}
            fold_metrics_records.append(rec)
            
            raw_predictions[model_name]["y_true"].append(y_test)
            raw_predictions[model_name]["y_prob"].append(probs)

    fold_metrics_df = pd.DataFrame(fold_metrics_records)

    # Compute Mean +/- Std across folds
    summary_rows = []
    for model_name in models.keys():
        m_df = fold_metrics_df[fold_metrics_df["Model"] == model_name]
        row = {"Model Architecture": model_name}
        for metric in ["Spatial AUC-ROC", "Spatial PR-AUC", "Brier Score", "F1-Score", "Sensitivity @ 90% Spec", "Capture @ Top 10%"]:
            mean_val = m_df[metric].mean()
            std_val = m_df[metric].std()
            row[metric] = f"{mean_val:.4f} ± {std_val:.4f}"
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    print("\n" + "=" * 102)
    print("      5-MODEL LEAVE-ONE-GROUP-OUT SPATIAL CROSS-VALIDATION RESULTS (CANADIAN HPAI)")
    print("=" * 102)
    print(summary_df.to_string(index=False))
    print("=" * 102 + "\n")

    summary_df.to_csv(os.path.join(output_dir, "five_model_spatial_cv_summary.csv"), index=False)

    # Generate the 3 publication figures
    generate_publication_plots(fold_metrics_df, raw_predictions, output_dir=output_dir)

    return summary_df, fold_metrics_df


if __name__ == "__main__":
    DATA_PATH = "data/Final_Geospatial_Modeling_Data_with_Coords.csv"
    if not os.path.exists(DATA_PATH):
        DATA_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "data", "Final_Geospatial_Modeling_Data_with_Coords.csv"))
    
    run_5model_spatial_benchmark(DATA_PATH, n_spatial_clusters=5, output_dir="benchmark_results")
