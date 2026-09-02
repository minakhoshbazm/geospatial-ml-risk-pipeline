# HPAI Modeling Specification & Prediction Target Construction

## 1. Overview
This document specifies the exact sample unit, target variable formulation, and rigorous cross-validation procedures utilized in the 5-model benchmarking pipeline (`benchmark_5models_spatial_cv.py`), fulfilling the requirements of **Major 27**.

## 2. Sample Unit Construction
- **Spatial Resolution**: 10km x 10km continuous hexagonal/square grid across the Canadian study area.
- **Temporal Resolution**: Daily snapshots, yielding a sample unit of **one 10km grid-cell day**.
- **Case Definition (Target = 1)**: Any 10km grid cell containing at least one confirmed commercial poultry HPAI outbreak on a specific date. 
  - *Multiple outbreaks within the same 10km cell on the same date are collapsed into a single positive presence record (binary target) to prevent overlapping spatial inflation.*

## 3. Date Anchoring & Pseudo-Absence Generation
- **Case Anchoring**: The "outbreak date" used to align dynamic environmental/climate predictors is the **date of official CFIA detection/confirmation**. Due to the biological infection-to-detection lag (typically 1-3 weeks), environmental variables captured on this date proxy the habitat suitability near the time of transmission.
- **Pseudo-Absence Anchoring (Target = 0)**: Control cells (pseudo-absences) are generated at a 1:10 ratio to cases.
  - **Date-Matched Ablation Protocol**: To ensure the model detects true spatial environmental gradients rather than merely seasonal progression, control cells are assigned the exact same dates as the sampled cases within their respective spatial-temporal strata.

## 4. Rigorous Model Evaluation & Tuning Scope
- **Spatial Block Assignment**: The study area is divided into $K=5$ geographic blocks using K-Means clustering on cell centroids.
- **Evaluation Protocol**: Leave-One-Group-Out (LOGO) Spatial Cross-Validation.
- **Exclusion Buffering**: To eliminate spatial autocorrelation leakage, a **≥50-km exclusion buffer** is enforced. Any validation points falling within 50km of the active training points are dropped from evaluation. This radius comfortably exceeds the maximum dynamic predictor support (wild bird density max lag = 50km).
- **Nested Hyperparameter Tuning**: 
  - Feature selection (NZV, Correlation pruning) and hyperparameter tuning (via Optuna) are strictly constrained to the *training fold*.
  - For models like XGBoost and TabM, an inner cross-validation loop optimizes hyperparameters solely on the $K-1$ training blocks before predicting the spatially isolated, buffered $K^{th}$ block.
