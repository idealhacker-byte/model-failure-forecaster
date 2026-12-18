# Model Failure Forecaster

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E?logo=scikit-learn&logoColor=white)
![GitHub Pages](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-222222?logo=github)
![License](https://img.shields.io/badge/License-MIT-green)

A **2-Stage Pre-Deployment ML Reliability Framework** that trains a dedicated Failure Prediction Meta-Model to forecast when a base machine learning model is likely to fail under unseen data conditions (covariate shift, missingness spikes, Gaussian noise, and outliers).

---

## Live Demo

- **Interactive Dashboard:** https://idealhacker-byte.github.io/model-failure-forecaster/

Use the live dashboard to test custom inputs (via form fields or JSON), simulate perturbation stress tests, inspect feature importance, and view instant `PASS` / `WARN` / `BLOCK` risk verdicts.

---

## Why This Project?

Most ML monitoring tools only detect failures **after** a model is already in production. **Model Failure Forecaster** shifts this left by stress-testing the model and training a custom meta-model **before** deployment to identify fragile data slices and high-risk operating regions.

---

## Architecture (2-Stage Pipeline)

1. **Stage 1 — Base Model:** Any scikit-learn compatible classifier trained on the primary task (e.g., RandomForest, LogisticRegression, GradientBoosting).
2. **Stage 2 — Failure Prediction Meta-Model:** Trained on unbiased out-of-fold predictions (`StratifiedKFold`) to predict whether Stage 1 will make an error (`y_fail = 1` if `y_pred != y_true`).

### Meta-Features Extracted
| Signal Type | Features | Purpose |
| :--- | :--- | :--- |
| **Model Uncertainty** | `max_prob`, `prob_margin`, `entropy` | Detects borderline, low-confidence predictions |
| **Data Quality & Shift** | `missing_count`, `max_abs_zscore`, `mean_abs_zscore` | Captures missingness spikes and covariate drift |
| **Anomaly Detection** | `anomaly_score` (`IsolationForest`) | Flags out-of-distribution samples |

---

## Key Features

- **Custom Input Risk Tester:** Enter single-sample values or paste JSON (`base_model_probs`, `missing_count`, `z-score`, `anomaly_score`) for instant risk scoring and plain-English reasoning.
- **Automated Perturbation Engine:** Controlled stress testing for missingness, Gaussian noise, mean shift, and extreme outliers.
- **Imbalance-Aware Evaluation:** Tracks **ROC-AUC**, **PR-AUC (Average Precision)**, and **Top-K Risk Capture** instead of misleading raw accuracy.

---

## Project Structure

```text
model-failure-forecaster/
├── index.html                  # Interactive GitHub Pages dashboard
├── forecaster/
│   ├── __init__.py             # Python package marker
│   ├── perturbations.py        # Missingness, noise, shift & outlier generators
│   └── meta_trainer.py         # Out-of-fold Failure Predictor training pipeline
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
