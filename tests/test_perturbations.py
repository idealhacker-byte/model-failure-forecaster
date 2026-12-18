import numpy as np
import pandas as pd
from forecaster.perturbations import (
    apply_mean_shift,
    inject_gaussian_noise,
    inject_missingness,
    inject_outliers,
)


def _sample_df():
    return pd.DataFrame({
        "age": [25.0, 30.0, 35.0, 40.0, 45.0],
        "income": [50000.0, 60000.0, 70000.0, 80000.0, 90000.0],
    })


def test_inject_missingness():
    df = _sample_df()
    out = inject_missingness(df, cols=["age"], rate=1.0, seed=42)
    assert out["age"].isna().all()
    assert out["income"].notna().all()


def test_inject_gaussian_noise():
    df = _sample_df()
    out = inject_gaussian_noise(df, cols=["income"], sigma_scale=0.5, seed=42)
    assert not np.allclose(out["income"].values, df["income"].values)


def test_apply_mean_shift():
    df = _sample_df()
    out = apply_mean_shift(df, cols=["age"], shift_stds=1.0)
    assert out["age"].mean() > df["age"].mean()


def test_inject_outliers():
    df = _sample_df()
    out = inject_outliers(df, cols=["income"], rate=1.0, multiplier=5.0, seed=42)
    assert not np.allclose(out["income"].values, df["income"].values)
