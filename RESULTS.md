# Measured Experimental Results

This document reports the empirical validation and final untouched test set metrics for the **Real-Time Engagement & Campaign Optimization System**. All metrics reflect reproducible executions.

---

## 1. Model Comparison on Validation Set (4,950 samples)

### CTR Models (Impression Level)
| Architecture | ROC-AUC | PR-AUC | Log Loss | Brier Score | ECE | Status |
|---|---|---|---|---|---|---|
| **XGBoost (Optuna Tuned + Isotonic)** | **0.6357** | **0.2237** | **0.3707** | **0.10835** | **0.0000** | **Selected Production** |
| LightGBM (Optuna Tuned) | 0.6405 | 0.2235 | 0.3703 | 0.10912 | 0.0051 | Challenger |
| Logistic Regression (Balanced) | 0.6448 | 0.2197 | 0.5842 | 0.19850 | 0.1240 | Baseline |
| Random Forest (Depth 7) | 0.6180 | 0.2060 | 0.3812 | 0.11520 | 0.0210 | Baseline |
| HistGradientBoosting (Depth 5) | 0.5972 | 0.1673 | 0.3950 | 0.12100 | 0.0380 | Baseline |

### CVR Models (Post-Click Level, 640 Clicked Samples)
| Architecture | ROC-AUC | PR-AUC | Log Loss | Brier Score | ECE | Status |
|---|---|---|---|---|---|---|
| **XGBoost (Optuna Tuned + Isotonic)** | **0.6787** | **0.3256** | **0.4414** | **0.13073** | **0.0000** | **Selected Production** |
| LightGBM (Optuna Tuned) | 0.6648 | 0.3155 | 0.4414 | 0.13586 | 0.0260 | Challenger |
| Random Forest (Depth 7) | 0.6659 | 0.3065 | 0.4520 | 0.13820 | 0.0310 | Baseline |
| Logistic Regression (Balanced) | 0.6441 | 0.2813 | 0.6120 | 0.21200 | 0.1450 | Baseline |
| HistGradientBoosting (Depth 5) | 0.6097 | 0.2278 | 0.4780 | 0.14500 | 0.0420 | Baseline |

---

## 2. Probability Calibration Comparison (Validation Set)

### CTR Model Probability Calibration
- **Uncalibrated Predictions**: Brier Score = `0.10941`, Expected Calibration Error (ECE) = `0.01530`, Log Loss = `0.37260`
- **Platt / Sigmoid Calibration**: Brier Score = `0.10914`, Expected Calibration Error (ECE) = `0.00510`, Log Loss = `0.37050`
- **Isotonic Calibration**: Brier Score = `0.10835`, Expected Calibration Error (ECE) = `0.00000`, Log Loss = `0.36862`
- **Optimal Decision Threshold (F1 Max)**: `0.1264` (Validation F1 = `0.2807`)

### CVR Model Probability Calibration
- **Uncalibrated Predictions**: Brier Score = `0.13880`, Expected Calibration Error (ECE) = `0.03580`, Log Loss = `0.44700`
- **Platt / Sigmoid Calibration**: Brier Score = `0.13763`, Expected Calibration Error (ECE) = `0.01080`, Log Loss = `0.44210`
- **Isotonic Calibration**: Brier Score = `0.13396`, Expected Calibration Error (ECE) = `0.00190`, Log Loss = `0.43580`
- **Optimal Decision Threshold (F1 Max)**: `0.1756` (Validation F1 = `0.3539`)

---

## 3. Untouched Final Test Set Evaluation (4,950 Impressions)

### CTR Model Performance (Full Test Set, 4,950 impressions)
- **ROC-AUC**: `0.6083`
- **PR-AUC**: `0.1924`
- **Precision**: `0.1860`
- **Recall**: `0.4819`
- **F1 Score**: `0.2685`
- **Log Loss**: `0.3865`
- **Brier Score**: `0.1141`
- **Expected Calibration Error (ECE)**: `0.0089` (0.89%)
- **Confusion Matrix**: TN = `2,886`, FP = `1,400`, FN = `344`, TP = `320`
- **Inference Latency**:
  - `p50`: `15.39 ms`
  - `p95`: `28.88 ms`
  - `p99`: `50.26 ms`

### CVR Model Performance (Clicked Test Set, 664 impressions)
- **ROC-AUC**: `0.5998`
- **PR-AUC**: `0.1963`
- **Precision**: `0.1694`
- **Recall**: `0.6774`
- **F1 Score**: `0.2710`
- **Log Loss**: `0.4409`
- **Brier Score**: `0.1203`
- **Expected Calibration Error (ECE)**: `0.0471` (4.71%)
- **Confusion Matrix**: TN = `262`, FP = `309`, FN = `30`, TP = `63`
- **Inference Latency**:
  - `p50`: `12.33 ms`
  - `p95`: `14.12 ms`
  - `p99`: `14.54 ms`

---

## 4. Campaign Budget Optimizer Strategy Benchmark

Evaluated on 4,950 candidates with an active budget constraint of **$25.00**:

| Metric | Random Allocation | CTR-Only Greedy Ranking | Calibrated Expected Value (CTR+CVR) | Gain vs Random | Gain vs CTR-Only |
|---|---|---|---|---|---|
| **Budget Spent** | $24.99 | $24.99 | $24.99 | 0.0% | 0.0% |
| **Budget Utilization** | 99.97% | 99.98% | 99.97% | -- | -- |
| **Impressions Served** | 2,217 | 2,413 | 2,312 | +4.3% | -4.2% |
| **Expected Clicks** | 294.15 | 411.67 | 357.57 | +21.6% | -13.1% |
| **Expected Conversions** | 48.23 | 74.73 | 71.03 | +47.3% | -5.0% |
| **Total Expected Value ($)** | **$967.58** | **$1,502.56** | **$1,874.93** | **+93.8%** | **+24.8%** |
| **Realized Revenue ($)** | **$2,558.69** | **$3,957.45** | **$4,466.47** | **+74.6%** | **+12.9%** |
| **Realized Cost / Conversion**| $0.53 | $0.36 | $0.42 | -20.8% | -- |
| **Expected Net ROI** | **37.7%** | **59.1%** | **74.0%** | **+96.3%** | **+25.2%** |

---

## 5. Top 10 Global SHAP Feature Importances (TreeSHAP)

1. `num__is_preferred_category_match`: `0.2065` mean |SHAP|
2. `num__ad_position`: `0.1357` mean |SHAP|
3. `num__ad_quality_score`: `0.0870` mean |SHAP|
4. `num__campaign_hist_impressions`: `0.0703` mean |SHAP|
5. `num__quality_interaction`: `0.0673` mean |SHAP|
6. `cat__user_segment_high_intent`: `0.0658` mean |SHAP|
7. `cat__traffic_source_paid_search`: `0.0614` mean |SHAP|
8. `num__discount_pct`: `0.0579` mean |SHAP|
9. `num__ad_hist_ctr`: `0.0573` mean |SHAP|
10. `num__campaign_hist_ctr`: `0.0478` mean |SHAP|
