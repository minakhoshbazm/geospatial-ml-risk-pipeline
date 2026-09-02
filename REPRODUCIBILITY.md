# Reproducibility Guide

This guide maps each table and figure from the ESWA manuscript to the exact Python script and configuration that produces it. This ensures that any team member can trace headline metrics and visualizations directly to the execution pipeline.

## 1. Core Execution Scripts

| Script | Purpose | Run Time (approx) |
|--------|---------|-------------------|
| `benchmark_5models_spatial_cv.py` | Core 5-model spatial block CV benchmark. Produces all metrics for Table 3 and base model binaries. | 1-2 hours |
| `run_multi_model_provincial_generalizability.py` | Runs the full 6-province LOPO matrix (Table S1). | 2-4 hours |
| `run_satellite_static_impact_analysis.py` | Runs the feature modality ablation (Full vs No-Satellite). | 30 minutes |
| `generate_all_model_risk_maps.py` | Applies trained models to the Oct 27 national grid to generate spatial risk maps. | 10 minutes |
| `generate_additional_scientific_figures.py` | Generates SHAP interaction plots, PR curves, and epistemic uncertainty maps. | 15 minutes |

## 2. Table Mapping

| Manuscript Table | Description | Generating Script | Output File |
|------------------|-------------|-------------------|-------------|
| **Table 1** | Predictor feature engineering | N/A (Methodology) | N/A |
| **Table 2** | Cross-validation protocols | N/A (Methodology) | N/A |
| **Table 3** | Benchmark Results (ROC, PR, etc) | `benchmark_5models_spatial_cv.py` | `benchmark_results/five_model_spatial_cv_summary.csv` |
| **Table 4** | Modality Ablation Statistics | `run_satellite_static_impact_analysis.py` | `benchmark_results/modality_analysis/feature_modality_ablation_summary.csv` |
| **Table S1 (New)** | Full LOPO 6x5 Matrix | `run_multi_model_provincial_generalizability.py` | `benchmark_results/ratio_provincial_analysis/provincial_generalizability_summary.csv` |

## 3. Figure Mapping

| Manuscript Figure | Description | Generating Script | Output File |
|-------------------|-------------|-------------------|-------------|
| **Figure 1** | Pipeline Schematic | External (Visio/OmniGraffle) | N/A |
| **Figure 2** | Epidemiological Seasonality | `run_temporal_seasonality_validation.py` | `benchmark_results/temporal_seasonality_analysis/epidemiological_seasonality_and_migration_curve.png` |
| **Figure 3** | Metric Comparison Bar Chart | `benchmark_5models_spatial_cv.py` | `benchmark_results/model_comparison_bar.png` |
| **Figure 4** | Baseline Risk Maps (5 panels) | `generate_all_model_risk_maps.py` | `benchmark_results/Model_Risk_Outputs/Canada_5Models_Comparative_National_Map.png` |
| **Figure 5** | Satellite Ablation Waterfall | `run_satellite_static_impact_analysis.py` | `benchmark_results/modality_analysis/modality_ablation_performance_waterfall.png` |
| **Figure 6** | Spatial Delta Risk Map | `run_satellite_static_impact_analysis.py` | `benchmark_results/modality_analysis/satellite_spatial_delta_risk_map.png` |
| **Figure 7** | SHAP PDP | `run_satellite_static_impact_analysis.py` | `benchmark_results/modality_analysis/satellite_static_shap_dependence_pdp.png` |
| **Figure 8** | Ratio Sensitivity Curves | `run_multi_model_ratio_analysis.py` | `benchmark_results/ratio_provincial_analysis/case_control_ratio_impact_curves.png` |
| **Figure 9** | Provincial ROC/PR Curves | `run_multi_model_provincial_generalizability.py` | `benchmark_results/ratio_provincial_analysis/provincial_spatial_roc_pr_curves.png` |
| **Figure 10** | Provincial Brier Sensitivity | `run_multi_model_provincial_generalizability.py` | `benchmark_results/provincial_5models/multi_model_provincial_brier_sensitivity_comparison.png` |
| **Figure 11** | Spatial CV Blocks Map | `generate_additional_scientific_figures.py` | `benchmark_results/spatial_cv_blocks_canada_map.png` |
| **Figure 12** | Calibration Curves | `generate_additional_scientific_figures.py` | `benchmark_results/calibration_reliability_curves.png` |
| **Figure 13** | Cumulative Gain Curve | `generate_additional_scientific_figures.py` | `benchmark_results/surveillance_cumulative_gain_curve.png` |
| **Figure 14** | Grouped SHAP Breakdown | `generate_additional_scientific_figures.py` | `benchmark_results/shap_feature_importance_breakdown.png` |
| **Figure 15** | Epistemic Uncertainty Map | `generate_additional_scientific_figures.py` | `benchmark_results/multi_model_spatial_uncertainty_map.png` |
