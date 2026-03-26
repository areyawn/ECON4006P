"""
SVI Surface Deviation Filter
=============================
Fits the SVI (Stochastic Volatility Inspired) parametric smile to each
daily option chain snapshot and computes the deviation between market IV
and the theoretical SVI-fitted IV at ATM strikes.

surface_deviation = iv_market - iv_svi_fitted

When deviation > 0, ATM options are overpriced relative to the smooth
theoretical smile → selling premium is favourable.

The output is a daily table: (date, svi_deviation) that the backtest
engine uses as an entry filter.

Usage:
    python svi_surface_fit.py          # builds the SVI deviation table
"""

import pandas as pd
import numpy as np
from scipy.optimize import minimize, differential_evolution
from pathlib import Path
from datetime import time as dt_time
from _config import (
    research_parquet,
    research_dir,
    UNDERLYING,
)


# ─── SVI Model ───────────────────────────────────────────────────────────────
def svi_total_variance(k, a, b, rho, m, sigma):
    """SVI parameterisation of total implied variance w(k).

    w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))

    Parameters
    ----------
    k : array-like  — log-moneyness = log(K / F)
    a, b, rho, m, sigma : SVI parameters

    Returns
    -------
    w : array-like  — total implied variance (IV^2 * T)
    """
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma ** 2))


def fit_svi(k, w_market, initial_guess=None):
    """Fit SVI parameters using differential_evolution global optimizer
    with L-BFGS-B local polish.

    Parameters
    ----------
    k : np.ndarray  — log-moneyness values
    w_market : np.ndarray  — observed total variance (IV² * T)
    initial_guess : ignored (kept for API compatibility)

    Returns
    -------
    params : dict with keys {a, b, rho, m, sigma} or None if fit fails
    """
    if len(k) < 5:
        return None

    bounds = [
        (1e-6, 0.5),       # a
        (1e-6, 1.0),       # b
        (-0.999, 0.999),   # rho
        (-0.5, 0.5),       # m
        (1e-6, 2.0),       # sigma
    ]

    def objective(params):
        a, b, rho, m, sigma = params
        # No-butterfly-arbitrage constraint: a + b*sigma*sqrt(1-rho²) >= 0
        if a + b * sigma * np.sqrt(1 - rho**2) < 0:
            return 1e10
        w_fit = svi_total_variance(k, a, b, rho, m, sigma)
        return np.sum((w_fit - w_market) ** 2)

    try:
        result = differential_evolution(
            objective, bounds, maxiter=500, tol=1e-10, seed=42, polish=True
        )
        if result.success or result.fun < 1e-6:
            a, b, rho, m, sigma = result.x
            return {"a": a, "b": b, "rho": rho, "m": m, "sigma": sigma}
    except Exception:
        pass
    return None


# ─── Build daily SVI deviation table ─────────────────────────────────────────
def build_svi_deviation_table(research_path=None):
    """Compute daily SVI deviation for ATM options.

    For each trading day, fits SVI to the first available snapshot's
    IV smile (using all strikes across the nearest expiry) and computes:
        deviation = IV_market_ATM - IV_svi_fitted_ATM

    Returns a DataFrame with columns [date, svi_deviation, svi_fit_quality].
    """
    if research_path is None:
        research_path = research_parquet()

    print("Loading research data for SVI fitting...", flush=True)
    df = pd.read_parquet(str(research_path))
    df["date"] = pd.to_datetime(df["date"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["expiry_date"] = pd.to_datetime(df["expiry_date"])

    # Filter to valid IV
    df = df.dropna(subset=["iv", "strike_price", "atm_strike"])
    df = df[df["iv"] > 0.01]  # remove nonsense IV

    # Use the morning pre-entry window (09:15-10:00) for stability.
    # This ensures the SVI baseline is purely historical relative to the
    # strategy's entry window (starting at 10:00 AM), eliminating lookahead bias.
    df = df[(df["datetime"].dt.time >= dt_time(9, 15)) & (df["datetime"].dt.time <= dt_time(10, 0))]
    df["date_only"] = df["date"].dt.date

    # For each day, use nearest expiry only (most liquid)
    results = []
    unique_dates = sorted(df["date_only"].unique())
    total = len(unique_dates)

    for idx, d in enumerate(unique_dates):
        if idx % 100 == 0:
            print(f"  SVI fitting: {idx}/{total} days...", flush=True)

        day_data = df[df["date_only"] == d]
        if len(day_data) == 0:
            continue

        # Use nearest expiry (most liquid)
        nearest_exp = day_data["expiry_date"].min()
        chain = day_data[day_data["expiry_date"] == nearest_exp]

        # Get ATM strike and spot
        atm = chain["atm_strike"].iloc[0]
        spot = chain.get("underlying_close")
        if spot is not None:
            spot = spot.iloc[0]
        if spot is None or pd.isna(spot) or spot <= 0:
            spot = atm  # fallback

        # Compute log-moneyness
        chain = chain.copy()
        chain["k"] = np.log(chain["strike_price"] / spot)

        # Get time to maturity
        ttm = chain["ttm_years"].iloc[0] if "ttm_years" in chain.columns else 1/365
        if pd.isna(ttm) or ttm <= 0:
            ttm = 1/365

        # Issue 3.2: Use latest snapshot in window (most current pre-entry state)
        latest_time = chain["datetime"].max()
        chain_snapshot = chain[chain["datetime"] == latest_time]

        # Use unique strikes (average IV across CE/PE for same strike — put-call parity)
        strike_iv = chain_snapshot.groupby("strike_price").agg(
            iv=("iv", "mean"),
            k=("k", "first"),
        ).reset_index()

        # Filter to reasonable moneyness range (|k| < 0.15 for index options)
        strike_iv = strike_iv[strike_iv["k"].abs() < 0.15]
        if len(strike_iv) < 5:
            results.append({"date": d, "svi_deviation": np.nan, "svi_fit_quality": np.nan})
            continue

        k_arr = strike_iv["k"].values
        w_market = (strike_iv["iv"].values ** 2) * ttm  # total variance

        # Fit SVI (global optimizer, no warm-start needed)
        params = fit_svi(k_arr, w_market)

        if params is None:
            results.append({"date": d, "svi_deviation": np.nan, "svi_fit_quality": np.nan})
            continue

        # Compute deviation at ATM (k ≈ 0)
        k_atm = np.log(atm / spot)
        w_atm_fitted = svi_total_variance(k_atm, **params)
        iv_atm_fitted = np.sqrt(w_atm_fitted / ttm) if w_atm_fitted > 0 and ttm > 0 else np.nan

        # Get market ATM IV (closest strike to ATM)
        atm_row = strike_iv.iloc[(strike_iv["strike_price"] - atm).abs().argsort()[:1]]
        iv_atm_market = atm_row["iv"].values[0]

        deviation = iv_atm_market - iv_atm_fitted if pd.notna(iv_atm_fitted) else np.nan

        # Fit quality: RMSE of fitted vs market
        w_fitted = svi_total_variance(k_arr, **params)
        rmse = np.sqrt(np.mean((w_fitted - w_market) ** 2))

        results.append({
            "date": d,
            "svi_deviation": deviation,
            "svi_fit_quality": rmse,
            "iv_atm_market": iv_atm_market,
            "iv_atm_fitted": iv_atm_fitted,
        })

    out = pd.DataFrame(results)
    out["date"] = pd.to_datetime(out["date"])

    # Save
    out_path = research_dir() / f"{UNDERLYING}_svi_deviation.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)

    # Also save CSV for inspection
    csv_path = out_path.with_suffix(".csv")
    out.to_csv(csv_path, index=False)

    print(f"\n{'='*60}")
    print(f"SVI Surface Deviation Summary ({UNDERLYING})")
    print(f"{'='*60}")
    valid = out["svi_deviation"].dropna()
    print(f"  Days fitted:    {len(valid)} / {total}")
    print(f"  Mean deviation: {valid.mean():.6f}")
    print(f"  Median:         {valid.median():.6f}")
    print(f"  Std:            {valid.std():.6f}")
    print(f"  Q25:            {valid.quantile(0.25):.6f}")
    print(f"  Q75:            {valid.quantile(0.75):.6f}")
    print(f"  Days deviation > 0: {(valid > 0).sum()} ({(valid > 0).mean()*100:.1f}%)")
    print(f"\n  Saved: {out_path}")
    print(f"  CSV:   {csv_path}")

    return out


if __name__ == "__main__":
    build_svi_deviation_table()
