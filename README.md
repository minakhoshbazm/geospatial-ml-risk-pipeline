# Geospatial Machine Learning Pipeline for Spatiotemporal HPAI Risk Modeling

[![Python Version](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![ML Framework](https://img.shields.io/badge/scikit--learn-1.2+-orange.svg)](https://scikit-learn.org/)
[![Model](https://img.shields.io/badge/XGBoost-1.7+-green.svg)](https://xgboost.readthedocs.io/)
[![Report](https://img.shields.io/badge/report-PDF%20Generator-red.svg)](./results/HPAI_ICDM_academic_report.pdf)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

This repository contains a leakage-aware, end-to-end geospatial machine learning pipeline designed to model and predict the spatiotemporal risk of Highly Pathogenic Avian Influenza (HPAI) outbreaks. Combining static environmental variables, dynamic weather, dynamic satellite land-cover indicators, wild bird abundance lags, and outbreak proximity, the pipeline builds, tunes, evaluates, and interprets predictive models at a national scale.

Designed to meet rigorous academic standards (suitable for data-mining venues like ICDM), the pipeline implements leakage-controlled preprocessing, prospective temporal holdouts, geographic transferability checks (province-level holdouts), spatial block cross-validation, conceptual feature group ablation, and probability calibration.

---

## 🎯 Key Core Features

- **Leakage-Aware Preprocessing Pipeline (`FoldPreprocessor`)**: To guarantee valid generalization, preprocessing steps—such as median imputation, near-zero-variance (NZV) filtering, and high-correlation pruning—are encapsulated within a custom scikit-learn transformer and executed strictly inside training cross-validation folds.
- **Nested Feature-Set Comparison**: Evaluates the incremental predictive power of environmental dynamics across four nested feature configurations:
  1. *Set 1 Static Baseline*: Road density, built infrastructure, poultry densities, and wetland proximity.
  2. *Set 2 Static + Weather*: Adds real-time weather features (temperature, wind, precipitation).
  3. *Set 3 Static + Weather + Dynamic Satellite*: Adds vegetation indexes (NDVI) and dynamic satellite land-cover ratios (water, crops, flooded vegetation).
  4. *Set 4 Full Dynamic Model*: Adds epidemiological pressure predictors (log wild bird abundance lags, recent outbreak distances).
- **Geographic and Spatial Transferability Testing**: 
  - *Province Holdout*: Evaluates model transferability across major regions (e.g., Ontario, Quebec, British Columbia, Alberta) to measure how well relationships generalize to unseen geographies.
  - *Spatial Block Holdout*: Partitions the development area into spatial coordinate bins to control for spatial autocorrelation.
  - *Cell-ID Holdout*: Performs group-based cross-validation to assess prediction at completely unseen geographic cells.
- **Conceptual Feature-Group Ablation**: Systematically prunes conceptual categories (e.g., weather, wild birds, satellite indicators) from the full model to quantify the unique information contribution of each source.
- **Multi-Classifier Benchmarking**: Compares Gradient Boosted Trees (XGBoost & LightGBM/BRT) against Logistic Regression (GLM), Spline-expanded Generalized Additive Models (GAM), Support Vector Machines (SVM), and Random Forests.
- **Operational Utility Tools**: Includes probability calibration assessment (reliability curves/Brier scores), early-warning ranking surveillance simulation (Top-Risk recall/precision), and DBSCAN clustering to identify high-risk outbreak hotspots.
- **Automated PDF Report Generation**: Automatically parses experimental CSV results and generates a publication-ready, multi-page ICDM-style academic PDF report containing 13 tables and 25 figures.

---

## 📂 Repository Structure

```directory
├── data/
│   └── Final_Geospatial_Modeling_Data_with_Coords.csv   # Geospatial modeling dataset
├── manuscript/                                           # LaTeX manuscript source and assets
├── results/                                              # Output metrics, plots, and models
│   ├── final_xgboost_models/                             # Saved joblib model binaries (Sets 1-4)
│   ├── plots/                                            # Performance curves, error maps, and importance plots
│   │   ├── temporal_precision_recall_curves.png
│   │   ├── spatial_prediction_error_map_full_dynamic_xgboost.png
│   │   ├── grouped_feature_importance_set4.png
│   │   └── ...
│   ├── tables/                                           # Generated LaTeX, Markdown, and CSV tables
│   ├── HPAI_ICDM_academic_report.pdf                    # The generated final PDF report
│   └── ... metrics summaries (CSVs)
├── .gitignore                                            # Git ignore file (excludes virtual envs, temp files)
├── LICENSE                                               # Repository license
├── README.md                                             # Project README
├── run_rq1_dynamic_predictors.py                         # Core model training, tuning, and evaluation script
├── summarize_dynamic_generalizability.py                  # Aggregates spatial/temporal generalization metrics
├── summarize_uncertainty_results.py                      # Computes bootstrap confidence intervals
├── generate_academic_report.py                           # Compiles results into the final PDF document
└── make_grouped_importance_plot.R                        # R script for grouped feature importance plotting
```

---

## ⚙️ Installation & Getting Started

### Prerequisites
Make sure you have Python 3.9+ and Git installed on your machine.

### 1. Clone the Repository
```bash
git clone https://github.com/minakhoshbazm/minakhoshbazm-geospatial-ml-risk-pipeline.git
cd minakhoshbazm-geospatial-ml-risk-pipeline
```

### 2. Set Up a Virtual Environment & Install Dependencies
Create a virtual environment to keep dependencies isolated:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install core machine learning and visualization packages
pip install numpy pandas scikit-learn xgboost joblib matplotlib seaborn pillow
```

### 3. Run the Pipeline
The pipeline is designed to run sequentially:

* **Step 1: Train and Tune Models**  
  Run the nested feature-set experiments, spatial holdouts, and ablation studies:
  ```bash
  python run_rq1_dynamic_predictors.py
  ```
  *This script will tune models via GridSearchCV, perform evaluation, and save model binaries (`results/final_xgboost_models/`) and metric plots (`results/plots/`).*

* **Step 2: Generate Tables & Summarize Results**  
  Summarize generalizability across geographic blocks and compute uncertainty intervals:
  ```bash
  python summarize_dynamic_generalizability.py
  python summarize_uncertainty_results.py
  ```

* **Step 3: Compile the Academic PDF Report**  
  Generate the final multi-page PDF report incorporating all performance tables and plots:
  ```bash
  python generate_academic_report.py
  ```

---

## 📊 Visual Performance Showcase

Here are some of the primary evaluation plots generated by the pipeline, displaying the performance of the **Full Dynamic Model (Set 4)**:

### 1. Rare-Event Classification: Precision-Recall Curves
In high class-imbalance scenarios like outbreak modeling, PR curves are far more informative than standard ROC curves. The full dynamic model achieves a **PR-AUC of 0.987** on prospective temporal test data.
<p align="center">
  <img src="results/plots/temporal_precision_recall_curves.png" width="70%" alt="Precision-Recall Curves">
</p>

### 2. Interpretability: Grouped Feature Importance
Summed XGBoost gain importances grouped conceptually. Dynamic environmental features (satellite land-cover and NDVI dynamics) contribute the largest predictive power to the model's performance.
<p align="center">
  <img src="results/plots/grouped_feature_importance_set4.png" width="75%" alt="Grouped Feature Importance">
</p>

### 3. Spatial Auditing: Prediction Error Map
Visualizes the spatial distribution of predictions, detailing True Positives (TP), True Negatives (TN), False Positives (FP), and False Negatives (FN) to diagnose geographic bias.
<p align="center">
  <img src="results/plots/spatial_prediction_error_map_full_dynamic_xgboost.png" width="80%" alt="Spatial Prediction Error Map">
</p>

---

## 📝 Generated Academic Report Overview

The generated [Academic PDF Report](./results/HPAI_ICDM_academic_report.pdf) compiles the following standardized data-mining paper tables:
- **Table 1**: Temporal Test Performance by Feature Set (Sets 1-4)
- **Table 2**: Benchmark Classifier Comparison (XGBoost, SVM, RF, GLM, GAM)
- **Table 3**: Feature-Group Ablation Metrics
- **Table 4**: Province Holdout Performance (Ontario, Quebec, British Columbia, Alberta)
- **Table 5 & 6**: Cell-ID & Spatial Coordinate Block Cross-Validation summaries
- **Table 7**: Temporal Robustness across alternative chronological splits
- **Table 8**: Brier Score and Probability Calibration metrics
- **Table 9**: Early-Warning Surveillance Recall (Top 1%, 5%, 10% risk tiers)
- **Table 10**: Permutation-Importance rankings (PR-AUC drop)
- **Table 13**: DBSCAN Spatial Hotspot Clusters among top-tier risk predictions

---

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](./LICENSE) file for details.
