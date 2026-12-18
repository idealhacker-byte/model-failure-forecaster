import numpy as np
import pandas as pd


def inject_missingness(
    df: pd.DataFrame, cols: list[str], rate: float = 0.2, seed: int = 42
) -> pd.DataFrame:
    """Randomly set a fraction of values to NaN in selected columns."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    for col in cols:
        if col in out.columns:
            mask = rng.random(len(out)) < rate
            out.loc[mask, col] = np.nan
    return out


def inject_gaussian_noise(
    df: pd.DataFrame, cols: list[str], sigma_scale: float = 0.5, seed: int = 42
) -> pd.DataFrame:
    """Add Gaussian noise scaled by each column's standard deviation."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    for col in cols:
        if col in out.columns and pd.api.types.is_numeric_dtype(out[col]):
            std = out[col].std()
            if std > 0:
                noise = rng.normal(0, std * sigma_scale, size=len(out))
                out[col] = out[col] + noise
    return out


def apply_mean_shift(
    df: pd.DataFrame, cols: list[str], shift_stds: float = 1.0
) -> pd.DataFrame:
    """Simulate covariate shift by moving numeric feature means."""
    out = df.copy()
    for col in cols:
        if col in out.columns and pd.api.types.is_numeric_dtype(out[col]):
            std = out[col].std()
            out[col] = out[col] + (std * shift_stds)
    return out


def inject_outliers(
    df: pd.DataFrame,
    cols: list[str],
    rate: float = 0.05,
    multiplier: float = 5.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Inject extreme values into numeric columns."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    for col in cols:
        if col in out.columns and pd.api.types.is_numeric_dtype(out[col]):
            std = out[col].std()
            mean = out[col].mean()
            mask = rng.random(len(out)) < rate
            signs = rng.choice([-1, 1], size=mask.sum())
            out.loc[mask, col] = mean + signs * multiplier * std
    return out
