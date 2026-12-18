import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def build_meta_features(
    X: pd.DataFrame,
    probs: np.ndarray,
    train_mean: pd.Series,
    train_std: pd.Series,
    iso_forest: IsolationForest,
) -> pd.DataFrame:
    """Create meta-features that help predict whether the base model will fail."""
    meta = pd.DataFrame(index=X.index)

    # 1. Uncertainty signals from the base model
    sorted_probs = np.sort(probs, axis=1)
    meta["max_prob"] = sorted_probs[:, -1]
    meta["prob_margin"] = (
        sorted_probs[:, -1] - sorted_probs[:, -2]
        if probs.shape[1] > 1
        else sorted_probs[:, -1]
    )
    meta["entropy"] = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)

    # 2. Data quality & shift signals
    meta["missing_count"] = X.isna().sum(axis=1)
    numeric_cols = [c for c in train_mean.index if c in X.columns]
    if numeric_cols:
        z_scores = (
            (X[numeric_cols] - train_mean[numeric_cols]) / train_std[numeric_cols]
        ).abs()
        meta["max_abs_zscore"] = z_scores.max(axis=1).fillna(0.0)
        meta["mean_abs_zscore"] = z_scores.mean(axis=1).fillna(0.0)
        meta["anomaly_score"] = -iso_forest.score_samples(
            X[numeric_cols].fillna(train_mean[numeric_cols])
        )
    else:
        meta["max_abs_zscore"] = 0.0
        meta["mean_abs_zscore"] = 0.0
        meta["anomaly_score"] = 0.0

    return meta


def train_failure_predictor(base_model, X_train: pd.DataFrame, y_train: pd.Series):
    """
    Train a dedicated Failure Prediction Meta-Model using out-of-fold
    predictions to prevent overfitting/leakage.
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_probs = cross_val_predict(
        clone(base_model), X_train, y_train, cv=skf, method="predict_proba"
    )
    oof_preds = np.argmax(oof_probs, axis=1)
    y_fail = (oof_preds != np.asarray(y_train)).astype(int)

    numeric_cols = X_train.select_dtypes(include=[np.number]).columns
    train_mean = X_train[numeric_cols].mean()
    train_std = X_train[numeric_cols].std().replace(0, 1.0)

    iso_forest = IsolationForest(contamination=0.05, random_state=42)
    iso_forest.fit(X_train[numeric_cols].fillna(train_mean))

    X_meta = build_meta_features(X_train, oof_probs, train_mean, train_std, iso_forest)

    failure_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
    )
    failure_model.fit(X_meta, y_fail)

    fail_probs = failure_model.predict_proba(X_meta)[:, 1]
    print(f"Base model OOF failure rate: {y_fail.mean():.2%}")
    print(f"Failure Predictor ROC-AUC (train): {roc_auc_score(y_fail, fail_probs):.3f}")
    print(classification_report(y_fail, (fail_probs >= 0.5).astype(int)))

    base_model.fit(X_train, y_train)

    return {
        "base_model": base_model,
        "failure_model": failure_model,
        "train_mean": train_mean,
        "train_std": train_std,
        "iso_forest": iso_forest,
    }
