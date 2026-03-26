"""
F6: Deflated Sharpe Ratio (DSR)
Reads existing trades from D_backtest_engine output and sensitivity sweep
results from F1. Computes the Deflated Sharpe Ratio to adjust for
selection bias across the parameter sweep space.

References:
  Bailey & López de Prado (2014) "The Deflated Sharpe Ratio"
"""
import os
import sys

# ─── Layer-Awareness Override ───
if len(sys.argv) > 1:
    os.environ["UNDERLYING"] = sys.argv[1]

import pandas as pd
import numpy as np
from scipy.stats import norm as _norm
from pathlib import Path

from _config import (
    BASE, PARAMS, UNDERLYING,
    trades_short_parquet, daily_returns_short_parquet, manual_dir,
)

# Allow sys.argv[2] to override the trades file
if len(sys.argv) > 2:
    TRADES_FILE = Path(sys.argv[2])
else:
    TRADES_FILE = trades_short_parquet()


def robustness_dir():
    d = BASE / "1_intermediate" / "04_robustness"
    d.mkdir(parents=True, exist_ok=True)
    return d


def expected_max_sr(N, V_sr, euler_mascheroni=0.5772156649):
    """Expected maximum Sharpe ratio under N independent trials."""
    if N <= 1 or V_sr <= 0:
        return 0.0
    sqrt_v = np.sqrt(V_sr)
    gamma = euler_mascheroni
    z1 = _norm.ppf(1.0 - 1.0 / N)
    z2 = _norm.ppf(1.0 - 1.0 / (N * np.e))
    return float(sqrt_v * ((1 - gamma) * z1 + gamma * z2))


def deflated_sharpe_ratio(sr_hat, sr_all, T, skew=0.0, kurt=3.0):
    """
    Compute Deflated Sharpe Ratio.
    
    Args:
        sr_hat: observed Sharpe ratio (per-observation, NOT annualised)
        sr_all: array of Sharpe ratios from all trials (the selection pool)
        T: number of observations (daily returns)
        skew: skewness of returns
        kurt: excess kurtosis of returns (pandas convention)
    """
    sr_arr = np.asarray(sr_all, dtype=float)
    sr_arr = sr_arr[np.isfinite(sr_arr)]
    N = len(sr_arr)
    if N <= 1 or T <= 1:
        return np.nan
    V_sr = float(np.var(sr_arr, ddof=1))
    sr0 = expected_max_sr(N, V_sr)
    # Denominator adjustment for non-normality
    denom_sq = 1.0 - skew * sr_hat + (kurt / 4.0) * sr_hat ** 2
    if denom_sq <= 0:
        return np.nan
    z = (sr_hat - sr0) * np.sqrt(T - 1) / np.sqrt(denom_sq)
    return float(_norm.cdf(z))


def _apply_date_cutoff(df, date_col="entry_date"):
    """Truncate BANKNIFTY/FINNIFTY data at SEBI structural break (2024-11-19)."""
    from _config import get_backtest_end_date
    end = get_backtest_end_date()
    if end is None or df is None:
        return df
    df = df.copy()
    if date_col in df.columns:
        if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
            df[date_col] = pd.to_datetime(df[date_col])
        return df[df[date_col].dt.date <= end]
    return df


def main():
    # 1. Load existing trades (no backtest rerun)
    if not TRADES_FILE.exists():
        print(f"Error: Trades file not found: {TRADES_FILE}. Run D_backtest_engine.py first.")
        return

    trades = pd.read_parquet(TRADES_FILE)
    trades = _apply_date_cutoff(trades)
    
    starting_cap = PARAMS.get("starting_capital", 50_000_000)

    # 2. Compute SR and distributional moments from existing trades
    if "pnl_pct" in trades.columns:
        pnl_pcts = trades["pnl_pct"].dropna()
    else:
        pnl_pcts = trades["pnl_net"].dropna() / starting_cap

    skew = float(pnl_pcts.skew())
    kurt = float(pnl_pcts.kurtosis())  # pandas = excess kurtosis

    # Compute daily Sharpe from daily returns file (matches D's output exactly)
    daily_path = daily_returns_short_parquet()
    if daily_path.exists():
        daily_df = pd.read_parquet(daily_path)
        # Exclude warmup period (2020) — no trades execute before LIVE_TRADING_START
        from _config import LIVE_TRADING_START, get_backtest_end_date
        if "date" in daily_df.columns:
            daily_df["date"] = pd.to_datetime(daily_df["date"])
            daily_df = daily_df[daily_df["date"] >= pd.Timestamp(LIVE_TRADING_START)]
            # Truncate
            end = get_backtest_end_date()
            if end is not None:
                daily_df = daily_df[daily_df["date"].dt.date <= end]
        if PARAMS.get("compounding_enabled", True) and "account_value" in daily_df.columns:
            prev_eq = daily_df["account_value"].shift(1).fillna(starting_cap)
            daily_ret = daily_df["pnl"] / prev_eq
        else:
            daily_ret = daily_df["pnl"] / starting_cap
        
        std_ret = daily_ret.std()
        sr_daily = daily_ret.mean() / std_ret if std_ret > 0 else 0
        sharpe_ann = sr_daily * np.sqrt(252)
        T = len(daily_ret)
    else:
        # Fallback: per-trade Sharpe
        sr_daily = pnl_pcts.mean() / pnl_pcts.std() if pnl_pcts.std() > 0 else 0
        sharpe_ann = sr_daily * np.sqrt(252)
        T = len(pnl_pcts)

    # 3. Load the pool of Sharpe ratios from sensitivity sweep
    # Try the new robustness directory first, then fall back to manual_dir
    r_dir = robustness_dir()
    sweep_path = r_dir / f"{UNDERLYING}_sensitivity_results_summary.csv"
    if not sweep_path.exists():
        # Fallback to old path
        sweep_path = manual_dir() / f"{UNDERLYING}_sensitivity_results.csv"
    
    if not sweep_path.exists():
        print(f"Error: Sweep results not found at {sweep_path}")
        print("Please run F1_robustness_sensitivity.py first.")
        return

    sweep_df = pd.read_csv(sweep_path)
    if "sharpe" in sweep_df.columns:
        sr_all = sweep_df["sharpe"].dropna().values / np.sqrt(252)  # de-annualise
    elif "sr_per_trade" in sweep_df.columns:
        sr_all = sweep_df["sr_per_trade"].dropna().values
    else:
        print(f"Error: No Sharpe column found in {sweep_path}")
        return

    # 4. Compute DSR
    dsr = deflated_sharpe_ratio(sr_daily, sr_all, T, skew, kurt)

    print(f"\n{'='*50}")
    print(f"    DEFLATED SHARPE RATIO (DSR) — {UNDERLYING}")
    print(f"{'='*50}")
    print(f"Observed Sharpe (Ann): {sharpe_ann:.4f}")
    print(f"SR per day (raw):      {sr_daily:.6f}")
    print(f"Total Days (T):        {T}")
    print(f"Skewness:              {skew:.4f}")
    print(f"Kurtosis (Excess):     {kurt:.4f}")
    print(f"\nSelection Pool Statistics (from Sweep):")
    print(f"Trials (N):            {len(sr_all)}")
    print(f"Expected Max SR (sr0): {expected_max_sr(len(sr_all), np.var(sr_all, ddof=1)):.6f}")
    print(f"{'-'*50}")
    print(f"DEFLATED SHARPE RATIO: {dsr:.4f}")
    print(f"{'='*50}")

    if dsr > 0.95:
        print("→ High confidence (p > 0.95) that the strategy is NOT a lucky result of selection bias.")
    elif dsr > 0.8:
        print("→ Moderate confidence. Some risk of backtest overfitting.")
    else:
        print("→ Low confidence. The result is likely due to selection bias (lucky trials).")

    # Save
    manual_dir().mkdir(parents=True, exist_ok=True)
    out_path = manual_dir() / f"{UNDERLYING}_dsr_report.txt"
    with open(out_path, "w") as f:
        f.write(f"Observed Sharpe (Ann): {sharpe_ann:.4f}\n")
        f.write(f"DSR: {dsr:.4f}\n")
        f.write(f"Trials (N): {len(sr_all)}\n")
        f.write(f"Skewness: {skew:.4f}\n")
        f.write(f"Kurtosis: {kurt:.4f}\n")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
