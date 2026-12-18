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
<div align="center">

# Model Failure Forecaster

**A 2-Stage Pre-Deployment ML Reliability Framework**

*Predict when and where a machine learning model is likely to fail before it ever hits production.*

[![Live Demo](https://img.shields.io/badge/Live_Demo-Launch_Dashboard-2563EB?style=for-the-badge&logo=githubpages&logoColor=white)](https://idealhacker-byte.github.io/model-failure-forecaster/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-16A34A?style=for-the-badge)](LICENSE)

[Live Demo](https://idealhacker-byte.github.io/model-failure-forecaster/) · [Architecture](#-architecture-2-stage-pipeline) · [How to Use](#-how-to-use) · [Roadmap](#-roadmap)

</div>

---

## Why Model Failure Forecaster?

Most ML monitoring tools react **after** a model breaks in production. **Model Failure Forecaster** shifts reliability left by training a dedicated **Failure Prediction Meta-Model** that inspects uncertainty, data drift, missingness, and anomalies **before** deployment.

| Traditional Monitoring | Model Failure Forecaster |
| :--- | :--- |
| Post-deployment alerting | **Pre-deployment stress testing & risk scoring** |
| Relies on delayed ground-truth labels | **Predicts failure probability at inference time** |
| Single global accuracy metric | **Sample-level `PASS` / `WARN` / `BLOCK` verdicts** |

---

## Architecture (2-Stage Pipeline)

```mermaid
flowchart LR
    A[Raw Input / Batch] --> B[Stage 1: Base ML Model]
    B --> C[Probabilities & Uncertainty]
    A --> D[Data Shift & Missingness]
    A --> E[IsolationForest Anomaly Score]
    C --> F[Meta-Feature Vector]
    D --> F
    E --> F
    F --> G[Stage 2: Failure Predictor Meta-Model]
    G --> H{Risk Score}
    H -->|"< 0.40"| I[PASS - Safe]
    H -->|"0.40 - 0.69"| J[WARN - Review]
    H -->|">= 0.70"| K[BLOCK - High Risk]
