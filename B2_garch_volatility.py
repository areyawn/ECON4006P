"""
Optional GARCH(1,1) and EGARCH(1,1) for conditional volatility from spot returns.
Use as filter (e.g. enter when conditional vol > median) and as regressor in Phase 5.
Requires: arch package (pip install arch).
"""
import numpy as np
import pandas as pd
from pathlib import Path

try:
    from arch import arch_model
    _HAS_ARCH = True
except ImportError:
    _HAS_ARCH = False


def daily_returns_from_research(research_parquet_path: Path) -> pd.DataFrame:
    """Load research, get one spot per day (e.g. close), compute daily log return. Returns DataFrame with date, return."""
    df = pd.read_parquet(research_parquet_path)
    if "underlying_close" not in df.columns or "date" not in df.columns:
        raise ValueError("Research table needs date and underlying_close")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    # One price per day: use last observation of the day
    daily_price = df.groupby("date")["underlying_close"].last().reset_index()
    daily_price = daily_price.sort_values("date")
    daily_price["return"] = np.log(daily_price["underlying_close"].astype(float) + 1e-12).diff()
    return daily_price[["date", "return"]].dropna(subset=["return"])


def fit_garch_conditional_vol(
    returns: np.ndarray,
    p: int = 1,
    q: int = 1,
) -> np.ndarray:
    """
    Fit GARCH(p,q) and return conditional volatility (same length as returns).
    returns: 1d array of daily (or intraday) returns.
    """
    if not _HAS_ARCH:
        return np.full(len(returns), np.nan)
    # arch_model expects returns to be scaled, e.g., by 100 for percentage returns
    # We scale by 100 for fitting and then scale back the conditional volatility
    model = arch_model(returns * 100, vol="Garch", p=p, q=q, rescale=False, dist='t')
    res = model.fit(disp="off", options={'maxiter': 200})
    cv = res.conditional_volatility
    return (cv.values if hasattr(cv, 'values') else cv) / 100


def fit_egarch_conditional_vol(
    returns: np.ndarray,
    p: int = 1,
    q: int = 1,
) -> np.ndarray:
    """
    Fit EGARCH(p,q) and return conditional volatility (same length as returns).
    returns: 1d array of daily (or intraday) returns.
    """
    if not _HAS_ARCH:
        return np.full(len(returns), np.nan)
    # arch_model expects returns to be scaled, e.g., by 100 for percentage returns
    # We scale by 100 for fitting and then scale back the conditional volatility
    model = arch_model(returns * 100, vol="EGarch", p=p, q=q, rescale=False, dist='t')
    res = model.fit(disp="off", options={'maxiter': 200})
    cv = res.conditional_volatility
    return (cv.values if hasattr(cv, 'values') else cv) / 100


def build_conditional_vol_series(
    research_parquet_path: Path,
    output_parquet_path: Path = None,
    min_fit_obs: int = 60,
) -> pd.DataFrame:
    """
    Compute 1-step-ahead GARCH conditional volatility using expanding window.
    Forecast for day T uses GARCH fitted on returns up to day T-1 only.
    No look-ahead bias.
    Returns DataFrame with columns: date, return, cond_vol_garch, cond_vol_egarch.
    """
    daily = daily_returns_from_research(research_parquet_path)
    ret = daily["return"].values
    n = len(ret)

    if n < min_fit_obs + 10:
        daily["cond_vol_garch"] = np.nan
        daily["cond_vol_egarch"] = np.nan
        if output_parquet_path:
            output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
            daily.to_parquet(output_parquet_path, index=False)
        return daily

    cond_vol_garch = np.full(n, np.nan)
    cond_vol_egarch = np.full(n, np.nan)

    for i in range(min_fit_obs, n):
        train_ret = ret[:i]   # data up to day i-1
        try:
            cv_g = fit_garch_conditional_vol(train_ret)
            # Predict 1-step-ahead: use the last conditional vol from the fit
            cond_vol_garch[i] = float(cv_g[-1]) if len(cv_g) > 0 else np.nan
        except Exception:
            cond_vol_garch[i] = np.nan
        try:
            cv_e = fit_egarch_conditional_vol(train_ret)
            cond_vol_egarch[i] = float(cv_e[-1]) if len(cv_e) > 0 else np.nan
        except Exception:
            cond_vol_egarch[i] = np.nan

    daily["cond_vol_garch"] = cond_vol_garch
    daily["cond_vol_egarch"] = cond_vol_egarch

    if output_parquet_path:
        output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
        daily.to_parquet(output_parquet_path, index=False)
    return daily


def main():
    """Build GARCH and EGARCH conditional vol series for configured underlying."""
    if not _HAS_ARCH:
        print("arch package not installed. pip install arch")
        return
    from _config import research_parquet, garch_cond_vol_parquet, garch_cond_vol_csv, manual_dir

    research_path = research_parquet()
    out_path = garch_cond_vol_parquet()
    csv_path = garch_cond_vol_csv()
    if not research_path.exists():
        print(f"Research file not found: {research_path}")
        return
    daily = build_conditional_vol_series(research_path, out_path)
    manual_dir().mkdir(parents=True, exist_ok=True)
    daily.to_csv(csv_path, index=False)
    print(f"Saved conditional vol (GARCH and EGARCH) to {out_path}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()

