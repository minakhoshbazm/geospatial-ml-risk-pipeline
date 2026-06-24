# Geospatial Machine Learning Pipeline for Spatiotemporal HPAI Risk Modeling

[![Python Version](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![ML Framework](https://img.shields.io/badge/scikit--learn-1.2+-orange.svg)](https://scikit-learn.org/)
[![Model](https://img.shields.io/badge/XGBoost-1.7+-green.svg)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

This repository contains a leakage-aware, end-to-end geospatial machine learning pipeline designed to model and predict the spatiotemporal risk of Highly Pathogenic Avian Influenza (HPAI) outbreaks. Combining static environmental variables, dynamic weather, dynamic satellite land-cover indicators, wild bird abundance lags, and outbreak proximity, the pipeline builds, tunes, evaluates, and interprets predictive models at a national scale.

---

## 🛠️ The Machine Learning Pipeline

The pipeline is designed to be mathematically rigorous, preventing data leakage across spatiotemporal boundaries while extracting maximum predictive value from high-dimensional, multi-modal geospatial data.

```mermaid
graph TD
    A[Raw Geospatial Data] --> B[Spatiotemporal Split]
    B -->|Training Split| C[GridSearchCV / Tuning]
    B -->|Temporal Holdout| H[Final Model Evaluation]
    
    subgraph FoldPreprocessor [Leakage-Free Fold-Level Preprocessing]
        C1[1. Median Imputation] --> C2[2. Near-Zero Variance Filter]
        C2 --> C3[3. Pearson Correlation Pruning]
    end
    
    C --> FoldPreprocessor
    FoldPreprocessor --> D[Model Training & Hyperparameter Search]
    D --> E[Best Model Fit]
    
    E --> H
    H --> I[PR-AUC & ROC-AUC Metrics]
    H --> J[Grouped Permutation Importance]
    H --> K[DBSCAN Hotspot Clustering]
```

### 1. Feature Engineering
The pipeline processes 97 candidate predictors categorized into **9 conceptual feature groups**:
*   **Static Poultry Density/Diversity**: Logs of chicken and duck densities and poultry diversity (phi-index) representing local host availability.
*   **Road Accessibility**: Distance to highway networks (km) and road density.
*   **Static Water Proximity**: Distances and area fractions of seasonal and permanent water bodies.
*   **Built Infrastructure**: Urban and built-up land cover fractions.
*   **Weather Windows**: Lags (7, 14, 30, and 90 days) of mean temperature, precipitation, wind speed, and wind direction.
*   **Dynamic Satellite Land-Cover**: Short-term dynamics (14, 30, and 90 days) of land cover classes (water, crops, flooded vegetation, snow/ice).
*   **NDVI Dynamics**: Normalized Difference Vegetation Index (NDVI) dynamics indicating crop and wild bird foraging habitats.
*   **Wild Bird Abundance Lags**: Dynamic spatial lags of wild bird counts (10km, 25km, and 50km radii) over time (lags 0 to 4).
*   **Recent Outbreak Distance**: Log-transformed geographic distance to outbreaks recorded within the last 7, 14, and 30 days.

To assess the value of dynamic variables, these groups are layered into **4 Nested Feature Sets**:
1.  **Set 1 (Static Baseline)**: Only static variables (poultry, roads, static water, built).
2.  **Set 2 (Static + Weather)**: Set 1 + dynamic weather lags.
3.  **Set 3 (Static + Weather + Dynamic Satellite)**: Set 2 + land-cover and NDVI dynamics.
4.  **Set 4 (Full Dynamic Model)**: Set 3 + wild bird lags and recent outbreak distances.

---

### 2. Leakage-Free Preprocessing (`FoldPreprocessor`)
A critical hazard in spatiotemporal modeling is **data leakage**, where statistics from test folds (e.g. global column medians or global correlations) influence the training folds. 

To prevent this, this pipeline implements `FoldPreprocessor`, a custom scikit-learn transformer (`BaseEstimator`, `TransformerMixin`) that is integrated directly into the `Pipeline` step of the `GridSearchCV` loop. Preprocessing parameters are fit **only** on the training fold and applied to the validation/test fold:

1.  **Median Imputation**:
    *   Missing values are imputed using column medians calculated **only** from the active training fold.
2.  **Near-Zero Variance (NZV) Filtering**:
    *   Predictors with variance below $10^{-12}$ in the training fold are dropped to eliminate constant features.
3.  **Pearson Correlation Pruning**:
    *   To improve model interpretability and reduce collinearity, a pairwise correlation matrix is computed for all numerical columns in the training fold.
    *   If two predictors exceed the correlation threshold ($|r| > 0.90$), the collinear feature is dropped. This reduces model complexity and prevents split bias in tree models.

---

### 3. Feature Selection & Model Evaluation
The pipeline automatically selects hyper-parameters and evaluates features using several robust methods:

*   **Tuning via Stratified CV**: Hyperparameters (number of estimators, max depth, learning rate, subsample ratios, and L2 regularization) are optimized using 3-fold stratified cross-validation on `average_precision` (PR-AUC) as the primary metric.
*   **XGBoost Gain Importance**: Tracks feature importance based on fractional information gain splits during tree construction.
*   **Permutation Feature Importance**: Evaluates feature relevance on the prospective test split by calculating the decrease in PR-AUC score when a feature's values are randomly shuffled. This captures complex feature interactions.
*   **Conceptual Ablation Analysis**: Systematically drops conceptual feature groups (e.g., "Minus Weather" or "Minus Dynamic Satellite") from the full model to observe the exact marginal drop in classification metrics.

---

## 📂 Repository Structure

```directory
├── results/                                              # Output metrics, models, and plots
│   ├── final_xgboost_models/                             # Saved joblib model binaries (Sets 1-4)
│   ├── plots/                                            # Performance curves, error maps, and importance plots
│   │   ├── temporal_precision_recall_curves.png
│   │   ├── spatial_prediction_error_map_full_dynamic_xgboost.png
│   │   ├── grouped_feature_importance_set4.png
│   │   └── ...
│   ├── tables/                                           # Generated performance metrics (LaTeX, Markdown, CSV)
│   └── ... metrics summaries (CSVs)
├── .gitignore                                            # Git ignore file (excludes virtual envs, temp files, and data)
├── LICENSE                                               # Repository license
├── README.md                                             # Project README
├── run_rq1_dynamic_predictors.py                         # Core model training, tuning, and evaluation script
├── summarize_dynamic_generalizability.py                  # Aggregates spatial/temporal generalization metrics
├── summarize_uncertainty_results.py                      # Computes bootstrap confidence intervals
└── make_grouped_importance_plot.R                        # R script for grouped feature importance plotting
```

> **Note on Data Privacy**: The source dataset containing raw spatiotemporal coordinator coordinates and outbreak metadata is confidential and excluded from the public repository via `.gitignore`. 

---

## ⚙️ Installation & Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/minakhoshbazm/minakhoshbazm-geospatial-ml-risk-pipeline.git
cd minakhoshbazm-geospatial-ml-risk-pipeline
```

### 2. Set Up a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install core machine learning and visualization packages
pip install numpy pandas scikit-learn xgboost joblib matplotlib seaborn pillow
```

### 3. Run the Pipeline
To train the nested feature models, run GridSearchCV hyperparameter optimization, perform spatial cross-validation, and execute ablation studies:
```bash
python run_rq1_dynamic_predictors.py
```
*This script will output optimized model binaries (`results/final_xgboost_models/`) and metric plots (`results/plots/`).*

To aggregate generalizability tables and calculate bootstrap confidence intervals:
```bash
python summarize_dynamic_generalizability.py
python summarize_uncertainty_results.py
```

---

## 📊 Visual Performance Showcase

Here are some of the evaluation plots generated by the pipeline:

### 1. Classification Metrics: Precision-Recall Curves
Because disease outbreaks represent rare events, PR curves are used to measure baseline classifier performance. The full dynamic model achieves a **PR-AUC of 0.987** on the prospective temporal test set.
<p align="center">
  <img src="results/plots/temporal_precision_recall_curves.png" width="70%" alt="Precision-Recall Curves">
</p>

### 2. Pipeline Interpretability: Grouped Feature Importance
Summed XGBoost gain importances grouped by their conceptual categories. Dynamic land-cover and NDVI dynamics hold the highest predictive gain in the model.
<p align="center">
  <img src="results/plots/grouped_feature_importance_set4.png" width="75%" alt="Grouped Feature Importance">
</p>

### 3. Spatial Auditing: Prediction Error Map
Visualizes the spatial distribution of True Positives (TP), True Negatives (TN), False Positives (FP), and False Negatives (FN) to diagnose geographic bias.
<p align="center">
  <img src="results/plots/spatial_prediction_error_map_full_dynamic_xgboost.png" width="80%" alt="Spatial Prediction Error Map">
</p>

---

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](./LICENSE) file for details.
