"""
HAR-RV (Heterogeneous AutoRegressive Realised Variance) Model — Phase 5 Upgrade.

Corsi (2009): RV_{t+1} = β₀ + β_D·RV_t + β_W·RV̄_t(5) + β_M·RV̄_t(22) + ε

Provides 1-day-ahead RV forecast per date, stored as a filter the backtest engine
can use to gate entry: only trade when IV² > HAR-RV forecast (variance is overpriced).

Output: {UNDERLYING}_har_rv_forecast.parquet with columns:
    date, rv, rv_w, rv_m, rv_forecast_har
"""
import numpy as np
import pandas as pd
from pathlib import Path


def build_har_features(daily_rv: pd.Series) -> pd.DataFrame:
    """
    Build the daily (D), weekly (W=5d), and monthly (M=22d) HAR-RV components.

    Parameters
    ----------
    daily_rv : pd.Series  — daily realised variance indexed by date, sorted ascending

    Returns
    -------
    DataFrame with columns: rv, rv_w, rv_m
    """
    rv = daily_rv.values.astype(float)
    n = len(rv)
    rv_w = np.full(n, np.nan)
    rv_m = np.full(n, np.nan)
    for i in range(n):
        if i >= 4:   # at least 5 observations
            rv_w[i] = np.nanmean(rv[max(0, i - 4): i + 1])
        if i >= 21:  # at least 22 observations
            rv_m[i] = np.nanmean(rv[max(0, i - 21): i + 1])
    return pd.DataFrame({"rv": rv, "rv_w": rv_w, "rv_m": rv_m}, index=daily_rv.index)


def fit_har_rv(har_df: pd.DataFrame) -> dict:
    """
    Robust fit of HAR-RV model using Huber regression.
    Downweights extreme RV observations that distort standard OLS.

    Returns dict with keys: beta0, beta_d, beta_w, beta_m, r2.
    """
    df = har_df.dropna(subset=["rv", "rv_w", "rv_m"])
    # Target: next-day RV (shift rv by -1)
    y = df["rv"].shift(-1).dropna()
    X_idx = y.index
    X = df.loc[X_idx, ["rv", "rv_w", "rv_m"]].copy()

    y_arr = y.values
    X_arr = X.values

    try:
        from sklearn.linear_model import HuberRegressor
        huber = HuberRegressor(epsilon=1.35, max_iter=200)
        huber.fit(X_arr, y_arr)
        y_hat = huber.predict(X_arr)
        ss_res = np.sum((y_arr - y_hat) ** 2)
        ss_tot = np.sum((y_arr - y_arr.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        return {
            "beta0": float(huber.intercept_),
            "beta_d": float(huber.coef_[0]),
            "beta_w": float(huber.coef_[1]),
            "beta_m": float(huber.coef_[2]),
            "r2": r2,
        }
    except Exception:
        # Fallback to OLS via normal equations if sklearn not available
        X_with_const = np.column_stack([np.ones(len(X_arr)), X_arr])
        try:
            beta = np.linalg.solve(X_with_const.T @ X_with_const, X_with_const.T @ y_arr)
            y_hat = X_with_const @ beta
            ss_res = np.sum((y_arr - y_hat) ** 2)
            ss_tot = np.sum((y_arr - y_arr.mean()) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
            return {"beta0": beta[0], "beta_d": beta[1], "beta_w": beta[2], "beta_m": beta[3], "r2": r2}
        except np.linalg.LinAlgError:
            return {"beta0": np.nan, "beta_d": np.nan, "beta_w": np.nan, "beta_m": np.nan, "r2": np.nan}


def generate_har_forecasts(
    daily_rv: pd.Series,
    min_fit_obs: int = 60,
    expanding: bool = True,
) -> pd.Series:
    """
    Generate 1-day-ahead out-of-sample HAR-RV forecasts using an expanding window.

    Parameters
    ----------
    daily_rv    : pd.Series indexed by date, sorted ascending
    min_fit_obs : minimum observations before first forecast (default 60 trading days)
    expanding   : True = expanding window (recommended for robustness)

    Returns
    -------
    pd.Series of forecasts indexed by date (forecast for day t uses info up to t-1)
    """
    har_df = build_har_features(daily_rv)
    indices = list(har_df.index)
    forecasts = pd.Series(np.nan, index=indices)

    for i in range(min_fit_obs, len(indices)):
        if expanding:
            train = har_df.iloc[:i]
        else:
            # Rolling 252-day window
            train = har_df.iloc[max(0, i - 252):i]

        params = fit_har_rv(train)
        if np.isnan(params["beta0"]):
            continue
        row = har_df.iloc[i]
        if np.isnan(row["rv_w"]) or np.isnan(row["rv_m"]):
            continue
        forecast = (
            params["beta0"]
            + params["beta_d"] * row["rv"]
            + params["beta_w"] * row["rv_w"]
            + params["beta_m"] * row["rv_m"]
        )
        forecasts.iloc[i] = max(forecast, 0.0)  # RV cannot be negative

    return forecasts


def build_har_rv_table(
    volatility_parquet_path: Path,
    output_parquet_path: Path,
    min_fit_obs: int = 60,
) -> pd.DataFrame:
    """
    Load vol table (from volatility_metrics.py), compute HAR-RV forecasts, save.

    Output columns: date, rv, rv_w, rv_m, rv_forecast_har
    """
    vt = pd.read_parquet(volatility_parquet_path)
    vt["date"] = pd.to_datetime(vt["date"]).dt.normalize()
    vt = vt.sort_values("date").dropna(subset=["rv"])

    # In B3 build_har_rv_table, after loading vt:
    daily_rv = vt.set_index("date")["rv"]
    rv_cap = daily_rv.quantile(0.99)
    daily_rv_capped = daily_rv.clip(upper=rv_cap)
    har_df = build_har_features(daily_rv_capped)
    forecasts = generate_har_forecasts(daily_rv_capped, min_fit_obs=min_fit_obs)

    out = har_df.copy()
    # Shift forecasts forward by 1 day so that the forecast stored at date T
    # was computed using features from date T-1 (available at market open on T).
    # Without this shift, the forecast at date T uses T's own full-day RV,
    # which is not yet observable at entry time (10:00 AM).
    out["rv_forecast_har"] = forecasts.shift(1)

    # ── HAR-log(RV) secondary output for dissertation robustness table ──
    # This uses log-space regression with Jensen's bias correction.
    # Does NOT feed into the backtest engine — purely for comparison.
    try:
        daily_log_rv = np.log(daily_rv_capped.clip(lower=1e-8))
        log_forecasts = generate_har_forecasts(daily_log_rv, min_fit_obs=min_fit_obs)
        # Back-transform with Jensen's bias correction
        residuals = daily_log_rv.values[min_fit_obs:] - log_forecasts.values[min_fit_obs:]
        residuals = residuals[np.isfinite(residuals)]
        bias_correction = np.exp(0.5 * np.nanvar(residuals)) if len(residuals) > 10 else 1.0
        out["rv_forecast_har_log"] = np.exp(log_forecasts) * bias_correction
        out["rv_forecast_har_log"] = out["rv_forecast_har_log"].clip(lower=0)
    except Exception as e:
        print(f"  HAR-log(RV) secondary output failed: {e}")

    out = out.reset_index().rename(columns={"index": "date"})
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()

    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_parquet_path, index=False)
    return out


def main():
    """Build HAR-RV forecast table for configured underlying."""
    from _config import volatility_table_parquet, har_rv_parquet, manual_dir, UNDERLYING

    vol_path = volatility_table_parquet()
    out_path  = har_rv_parquet()
    if not vol_path.exists():
        print(f"Volatility table not found: {vol_path}. Run volatility_metrics.py first.")
        return
    print(f"Fitting HAR-RV model for {UNDERLYING}...")
    out = build_har_rv_table(vol_path, out_path)
    # Print summary
    fit_params = fit_har_rv(build_har_features(
        out.set_index("date")["rv"].dropna()
    ))
    print(f"  HAR-RV R² (in-sample, full history): {fit_params['r2']:.4f}")
    print(f"  β_D={fit_params['beta_d']:.4f}  β_W={fit_params['beta_w']:.4f}  β_M={fit_params['beta_m']:.4f}")
    non_null = out["rv_forecast_har"].notna().sum()
    print(f"  Forecasts generated: {non_null} / {len(out)} days")
    csv_path = manual_dir() / f"{UNDERLYING}_har_rv_forecast.csv"
    manual_dir().mkdir(parents=True, exist_ok=True)
    out.to_csv(csv_path, index=False)
    print(f"  Saved: {out_path}")
    print(f"  CSV:   {csv_path}")


if __name__ == "__main__":
    main()
