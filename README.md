# Model Failure Forecaster

A **2-Stage Pre-Deployment ML Reliability Framework** that trains a dedicated Failure Prediction Meta-Model to forecast when a base ML model is likely to fail under unseen data conditions (missingness spikes, covariate shift, noise, and outliers).

## Live Demo
- **Interactive Dashboard:** https://YOUR-USERNAME.github.io/model-failure-forecaster/

## Features
- **Custom Input Risk Tester:** Test single samples via form fields or JSON (`base_model_probs`, `missing_count`, `z-score`, `anomaly_score`) for instant `PASS` / `WARN` / `BLOCK` verdicts.
- **2-Stage Meta-Model:** Uses out-of-fold probabilities, uncertainty metrics (entropy, margin), and shift signals (`IsolationForest` + z-scores) to predict base-model errors.
- **Perturbation Engine:** Automated stress-testing for missingness, Gaussian noise, mean shift, and outliers.

## Quick Start
```bash
git clone [https://github.com/YOUR-USERNAME/model-failure-forecaster.git](https://github.com/YOUR-USERNAME/model-failure-forecaster.git)
cd model-failure-forecaster
pip install -r requirements.txt
