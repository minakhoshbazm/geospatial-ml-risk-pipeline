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
    B -->|Training Split| C[Nested Optuna Hyperparameter Tuning]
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
To prevent this, this pipeline implements `FoldPreprocessor`, a custom scikit-learn transformer (`BaseEstimator`, `TransformerMixin`) that is integrated directly into the `Pipeline` alongside **Nested Optuna Hyperparameter Tuning**. Furthermore, we explicitly enforce a **50km spatial exclusion buffer** during cross-validation to guarantee that training instances are strictly spatially separated from test blocks, removing proximity-based auto-correlational leakage. Preprocessing parameters are fit **only** on the training fold and applied to the validation/test fold:

1.  **Median Imputation**:
    *   Missing values are imputed using column medians calculated **only** from the active training fold.
2.  **Near-Zero Variance (NZV) Filtering**:
    *   Predictors with variance below $10^{-12}$ in the training fold are dropped to eliminate constant features.
3.  **Pearson Correlation Pruning**:
    *   To improve model interpretability and reduce collinearity, a pairwise correlation matrix is computed for all numerical columns in the training fold.
    *   If two predictors exceed the correlation threshold ($|r| > 0.90$), the collinear feature is dropped. This reduces model complexity and prevents split bias in tree models.

-### 3. Multi-Model Benchmark & Spatial Cross-Validation
The pipeline automatically selects hyper-parameters, evaluates features, and benchmarks five diverse modeling architectures using rigorous spatial block cross-validation:

*   **Benchmarked Models**: 
    1. Tuned XGBoost (Baseline)
    2. LightGBM (Gradient Boosted Trees)
    3. Random Forest (Balanced Ensemble)
    4. TabM (Deep Tabular Neural Network)
    5. Bagging PU Learning (Positive-Unlabeled)
*   **Spatial Block Cross-Validation with Buffer**: To prevent spatial autocorrelation leakage, the study area is divided into K-means spatial clusters, and models are evaluated using Leave-One-Group-Out (LOGO) cross-validation, strictly isolated with a 50km spatial exclusion buffer.
*   **Uncertainty & Robustness (Bootstrapping)**: All evaluation metrics (Spatial PR-AUC, ROC-AUC, Brier Score, Capture @ Top 10%) are bounded by 95% Confidence Intervals derived via non-parametric bootstrapping (n=200). 
*   **Detection Bias Sensitivity**: Tests model robustness by systematically injecting sampling weights representing surveillance intensity (e.g., higher weights to cases detected in regions with high poultry density and road infrastructure).
*   **Leave-One-Province-Out (LOPO) Transferability**: Cross-validates predictive generalizability across entirely distinct Canadian provincial jurisdictions.
*   **Interpretation & SHAP**: Evaluates feature relevance on the spatial holdout splits by calculating the decrease in PR-AUC score when a feature's values are randomly shuffled. SHAP (SHapley Additive exPlanations) is used to interpret the 5-model ensemble.

---

## 📁 Repository Structure

```directory
├── results/                                              # Output metrics, models, and plots
├── benchmark_results/                                    # 5-Model ensemble maps and ablation results
├── .gitignore                                            # Git ignore file (excludes virtual envs, temp files, and data)
├── LICENSE                                               # Repository license
├── README.md                                             # Project README
├── benchmark_5models_spatial_cv.py                       # Core 5-model spatial CV benchmarking
├── generate_all_model_risk_maps.py                       # Generates Canada-wide ensemble risk maps
├── run_satellite_static_impact_analysis.py               # Feature modality ablation analysis
├── generate_additional_scientific_figures.py             # Generates scientific evaluation curves and SHAP
└── ...                                                   # Additional utility and plotting scripts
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
To benchmark the 5 models using spatial block cross-validation:
```bash
python benchmark_5models_spatial_cv.py
```

To generate the national ensemble risk maps and epistemic uncertainty maps:
```bash
python generate_all_model_risk_maps.py
python generate_additional_scientific_figures.py
```

To run the satellite versus static modality ablation analysis:
```bash
python run_satellite_static_impact_analysis.py
```

To run the Detection-Bias Sensitivity and Provincial Transferability analyses:
```bash
python run_detection_bias_sensitivity.py
python run_multi_model_provincial_generalizability.py
```

---

## 📊 Visual Performance Showcase

Here are some of the evaluation plots generated by the pipeline:

### 1. Classification Metrics: Surveillance Efficiency
Because disease outbreaks represent rare events, Surveillance Efficiency (Gain Curves) and PR-AUC are used to measure baseline classifier performance across the 5 models.
<p align="center">
  <img src="benchmark_results/surveillance_cumulative_gain_curve.png" width="70%" alt="Surveillance Efficiency">
</p>

### 2. Pipeline Interpretability: SHAP Feature Importance
Summed SHAP importance grouped by their conceptual categories. Dynamic land-cover, climate, and wild bird dynamics hold significant predictive gain in the model ensemble.
<p align="center">
  <img src="benchmark_results/shap_feature_importance_breakdown.png" width="75%" alt="Grouped Feature Importance">
</p>

### 3. Spatial Auditing: Epistemic Uncertainty Map
Visualizes the spatial geographic disagreement (Standard Deviation) across all 5 models to diagnose prediction confidence.
<p align="center">
  <img src="benchmark_results/multi_model_spatial_uncertainty_map.png" width="80%" alt="Spatial Uncertainty Map">
</p>

---

## 💾 Data Availability (Zenodo Archive)
For reproducibility, the fully aggregated feature matrix, geospatial evaluation grids, and frozen cross-validation indices are archived on Zenodo. Due to data privacy constraints regarding exact commercial poultry farm locations, spatial coordinates have been generalized (jittered) in the public release.

**Zenodo DOI**: *(To be assigned upon publication)*

---

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](./LICENSE) file for details.
