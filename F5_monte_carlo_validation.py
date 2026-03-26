"""
Monte Carlo Structural Validation — Phase 8 Upgrade.

Tests whether the empirical Sharpe ratio reflects a structural VRP edge or
statistical luck.

Method:
  1. Calibrate a simple stochastic volatility model from empirical spot + IV data.
  2. Simulate N synthetic spot paths.
  3. Run the strategy on each synthetic path using the same parameter set.
  4. Build the null distribution of Sharpe ratios under the calibrated model.
  5. Compare empirical Sharpe against this null.

If empirical Sharpe > 95th percentile of simulated distribution → structural edge
confirmed; the profitability cannot be explained by model dynamics alone.

Output:
  - 4_manual_checks/{UNDERLYING}_monte_carlo_sharpe_distribution.csv
  - Summary printed to stdout
"""
import sys
import os

# ─── Layer-Awareness Override ───
if len(sys.argv) > 1:
    os.environ["UNDERLYING"] = sys.argv[1]

import numpy as np
import pandas as pd
import copy
from pathlib import Path

from _config import (
    PARAMS as _CFG_PARAMS,
    UNDERLYING,
    manual_dir,
)

BASE_PARAMS = copy.deepcopy(_CFG_PARAMS)
BASE_PARAMS["verbose"] = False


# ─────────────────────────────────────────────────────────────────────────────
# 1. Calibrate Spot Model from Historical Data
# ─────────────────────────────────────────────────────────────────────────────

def calibrate_gbm_with_vol(spot_series: np.ndarray, daily_rv: np.ndarray) -> dict:
    """
    Calibrate a simple two-factor GBM:
      dS = μ·S·dt + σ(t)·S·dW

    where σ(t) is drawn from the empirical daily RV distribution (resampling).

    Returns:
      mu        : empirical drift (annualised)
      rv_samples: array of daily RV values for resampling
    """
    log_ret = np.diff(np.log(spot_series + 1e-12))
    mu_daily = np.nanmean(log_ret)
    mu_annualised = mu_daily * 252

    rv_valid = daily_rv[np.isfinite(daily_rv) & (daily_rv > 0)]
    return {"mu": mu_annualised, "rv_samples": rv_valid}


# ─────────────────────────────────────────────────────────────────────────────
# 2. Simulate Spot Paths
# ─────────────────────────────────────────────────────────────────────────────

def simulate_spot_paths(
    calibration: dict,
    n_paths: int = 1000,
    n_days: int = 250,
    bars_per_day: int = 375,
    seed: int = 42,
    nu: float = 5.0,
) -> np.ndarray:
    """
    Simulate N paths of 1-minute spot prices using empirical RV resampling
    with Student-t innovations (fat-tailed).

    Each simulated day:
      - Draw σ_day from empirical RV pool (intraday volatility)
      - Simulate `bars_per_day` 1-min returns from t(ν) scaled to match σ_bar

    Returns:
      paths   : np.ndarray of shape (n_paths, n_days * bars_per_day + 1)
      rv_days : np.ndarray of shape (n_paths, n_days) — rv draw used per day per path    """
    rng = np.random.default_rng(seed)
    rv_pool    = calibration["rv_samples"]
    mu_bar     = calibration["mu"] / (252 * bars_per_day)  # per-bar drift
    total_bars = n_days * bars_per_day

    # t_std_dev correction: t(nu) has std = sqrt(nu/(nu-2)).
    # Dividing draws by t_std_dev gives unit-variance innovations,
    # so sigma_bar correctly controls the daily volatility.
    # Computed ONCE here, outside all loops.
    if nu > 2.0:
        t_std_dev = np.sqrt(nu / (nu - 2.0))
    else:
        t_std_dev = 1.0

    paths   = np.ones((n_paths, total_bars + 1))
    rv_days = np.zeros((n_paths, n_days))   # store the rv draw for each (path, day)

    for path_idx in range(n_paths):
        bar = 0
        for day in range(n_days):
            rv_day = rng.choice(rv_pool)
            rv_days[path_idx, day] = rv_day          # save for strategy simulation
            sigma_bar = np.sqrt(rv_day / (252 * bars_per_day))
            raw_t_draws = rng.standard_t(df=nu, size=bars_per_day)
            returns = (raw_t_draws / t_std_dev) * sigma_bar + mu_bar
            for r in returns:
                if bar < total_bars:
                    paths[path_idx, bar + 1] = paths[path_idx, bar] * np.exp(r)
                    bar += 1

    return paths, rv_days


# ─────────────────────────────────────────────────────────────────────────────
# 3. Compute Strategy Return on Synthetic Path
# ─────────────────────────────────────────────────────────────────────────────

def simulate_straddle_strategy(
    spot_path: np.ndarray,
    params: dict,
    bars_per_day: int = 375,
    rv_days: np.ndarray = None,
) -> float:
    """
    Simplified strategy simulation on a synthetic spot path.

    Uses the empirical VRP mechanism: for each simulated day, the strategy
    collects premium = iv_rv_ratio * rv_day (the implied-over-realised spread)
    and pays out realised variance. The net daily P&L is proportional to the
    VRP spread, subject to profit target and stop-loss caps.

    Returns annualised Sharpe of simulated daily P&L.
    """
    n_days = len(spot_path) // bars_per_day
    if n_days < 5:
        return np.nan

    daily_pnl = []
    # Under the null hypothesis, assume no structural VRP edge (IV = RV on average).
    # Setting iv_rv_ratio=1.0 means the seller collects exactly fair premium —
    # any positive expected P&L from the null would be noise, not structural edge.
    # The empirical strategy uses iv_rv_ratio=1.2 as a filter gate, but the null
    # simulation must not encode that edge.
    iv_rv_ratio = 1.0
    profit_target_pct = params.get("profit_target_pct", 50.0) / 100
    stop_loss_pct = params.get("stop_loss_pct", 100.0) / 100
    rv_pool = np.array(params.get("rv_pool", [0.0001]))  # fallback only
    use_path_rv = (rv_days is not None and len(rv_days) >= n_days)

    for day in range(n_days):
        s = day * bars_per_day
        e = s + bars_per_day
        day_prices = spot_path[s:e]
        if len(day_prices) < 2:
            continue

        S = day_prices[0]
        log_ret = np.diff(np.log(day_prices + 1e-12))
        rv_realised = float(np.sum(log_ret ** 2))

        # ENTRY: Use the same rv draw that generated this path day.
        # This is the fair null: the seller knows the day's vol regime
        # (same information used to simulate the path) but not the
        # specific realised outcome.
        if use_path_rv:
            rv_forecast = float(rv_days[day])
        else:
            # Fallback if rv_days not provided (should not occur in normal use)
            rv_forecast = float(np.random.choice(rv_pool))
        iv_sq = (rv_forecast / 252.0) * iv_rv_ratio       
        # Premium collected (Short straddle proxy)
        notional_pct = 0.02
        premium_collected = S * notional_pct

        # P&L = (Premium - Realised Payout)
        if iv_sq > 0:
            pnl_pct = (iv_sq - rv_realised) / iv_sq
        else:
            pnl_pct = 0.0

        # Apply caps
        pnl_pct = min(pnl_pct, profit_target_pct)
        pnl_pct = max(pnl_pct, -stop_loss_pct)

        daily_pnl.append(pnl_pct * premium_collected)

    if len(daily_pnl) < 5 or np.std(daily_pnl) == 0:
        return 0.0
    arr = np.array(daily_pnl)
    return float(arr.mean() / arr.std() * np.sqrt(252))


# ─────────────────────────────────────────────────────────────────────────────
# 4. Run Monte Carlo
# ─────────────────────────────────────────────────────────────────────────────

def _apply_date_cutoff(df, date_col="date"):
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


def run_monte_carlo(
    research_parquet_path: Path,
    vol_table_path: Path,
    params: dict,
    n_paths: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Full Monte Carlo Structural Validation pipeline.
    Uses Student-t innovations calibrated from empirical return distribution.

    Returns dict with:
      simulated_sharpes, empirical_sharpe, p_value,
      pct_simulated_above, conclusion
    """
    from scipy.stats import t as t_dist

    from _config import LIVE_TRADING_START
    # Load empirical data
    df = pd.read_parquet(research_parquet_path, columns=["date", "underlying_close"])
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    # Apply date cutoff
    df = _apply_date_cutoff(df, "date")
    # Filter by LIVE_TRADING_START
    df = df[df["date"] >= pd.Timestamp(LIVE_TRADING_START)]
    prices = (
        df.groupby("date")["underlying_close"].last()
        .sort_index()
        .values
        .astype(float)
    )
    n_days_actual = max(int(len(prices) - 1), 250)
    print(f"  Backtest length: {n_days_actual} trading days (used for null path length)")

    vt = pd.read_parquet(vol_table_path)
    if "date" in vt.columns:
        vt["date"] = pd.to_datetime(vt["date"]).dt.normalize()
        vt = _apply_date_cutoff(vt, "date")
        vt = vt[vt["date"] >= pd.Timestamp(LIVE_TRADING_START)]
    rv = vt["rv"].dropna().values.astype(float)

    calibration = calibrate_gbm_with_vol(prices, rv)
    print(f"  Calibration: μ_annual={calibration['mu']:.4f}, RV pool size={len(calibration['rv_samples'])}")

    # Estimate Student-t degrees of freedom from empirical daily returns
    daily_ret = np.diff(np.log(prices + 1e-12))
    daily_ret_clean = daily_ret[np.isfinite(daily_ret)]
    try:
        nu_hat, _, _ = t_dist.fit(daily_ret_clean)
        nu_hat = max(nu_hat, 3.0)   # floor at 3 to ensure finite variance
        nu_hat = min(nu_hat, 30.0)  # cap at 30 (beyond this ≈ Gaussian)
    except Exception:
        nu_hat = 5.0  # sensible default for equity index returns
    print(f"  Estimated Student-t df (ν): {nu_hat:.2f}")

    print(f"  Simulating {n_paths} paths ({n_days_actual} days each) with t(ν={nu_hat:.1f}) innovations...")
    paths, rv_days_all = simulate_spot_paths(
        calibration, n_paths=n_paths, n_days=n_days_actual, seed=seed, nu=nu_hat
    )

    simulated_sharpes = []
    mc_params = {**params, "rv_pool": calibration["rv_samples"]}
    for i, path in enumerate(paths):
        sh = simulate_straddle_strategy(path, mc_params, rv_days=rv_days_all[i])
        simulated_sharpes.append(sh)

    sim_arr = np.array([s for s in simulated_sharpes if np.isfinite(s)])
    return {
        "simulated_sharpes": sim_arr,
        "n_paths": len(sim_arr),
        "sim_mean":   float(np.mean(sim_arr)),
        "sim_std":    float(np.std(sim_arr)),
        "sim_p95":    float(np.percentile(sim_arr, 95)),
        "sim_p99":    float(np.percentile(sim_arr, 99)),
        "nu_hat":     nu_hat,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """Run Monte Carlo structural validation for configured underlying."""
    from _config import (
        research_parquet, volatility_table_parquet, 
        trades_short_parquet, daily_returns_short_parquet,
        LIVE_TRADING_START, UNDERLYING, manual_dir, PARAMS,
        get_backtest_end_date
    )

    rp  = research_parquet()
    vtp = volatility_table_parquet()
    if not rp.exists():
        print(f"Research file not found: {rp}. Run A3_compute_greeks_iv.py first.")
        return
    if not vtp.exists():
        print(f"Volatility table not found: {vtp}. Run volatility_metrics.py first.")
        return

    # Get empirical Sharpe from daily returns file
    empirical_sharpe = None
    dp = daily_returns_short_parquet()
    if dp.exists():
        daily_df = pd.read_parquet(dp)
        daily_df["date"] = pd.to_datetime(daily_df["date"])
        daily_df = daily_df[daily_df["date"] >= pd.Timestamp(LIVE_TRADING_START)]
        # Apply end cutoff
        end = get_backtest_end_date()
        if end is not None:
            daily_df = daily_df[daily_df["date"].dt.date <= end]
        
        # Calculate annualised Sharpe on daily returns
        starting_cap = BASE_PARAMS.get("starting_capital", 50_000_000)
        if "pnl" in daily_df.columns:
            # Use compounding-aware returns if account_value exists
            if "account_value" in daily_df.columns:
                prev_eq = daily_df["account_value"].shift(1).fillna(starting_cap)
                rets = daily_df["pnl"] / prev_eq
            else:
                rets = daily_df["pnl"] / starting_cap
            
            if rets.std() > 0:
                empirical_sharpe = float(rets.mean() / rets.std() * np.sqrt(252))
    
    if empirical_sharpe is None:
        # Fallback to trades file if daily stats missing (less accurate as it ignores flat days)
        tp = trades_short_parquet()
        if tp.exists():
            trades_df = pd.read_parquet(tp)
            trades_df["date"] = pd.to_datetime(trades_df["entry_date"]).dt.normalize()
            trades_df = trades_df[trades_df["date"] >= pd.Timestamp(LIVE_TRADING_START)]
            daily = trades_df.groupby("date")["pnl_net"].sum()
            if daily.std() > 0:
                empirical_sharpe = float(daily.mean() / daily.std() * np.sqrt(252))

    print(f"\nMonte Carlo Structural Validation — {UNDERLYING}")
    print("=" * 60)
    if empirical_sharpe is not None:
        print(f"  Empirical Sharpe (from backtest): {empirical_sharpe:.4f}")

    results = run_monte_carlo(rp, vtp, PARAMS, n_paths=1000)

    print(f"\nSimulated Sharpe Distribution ({results['n_paths']} paths):")
    print(f"  Mean:   {results['sim_mean']:.4f}")
    print(f"  Std:    {results['sim_std']:.4f}")
    print(f"  95th:   {results['sim_p95']:.4f}")
    print(f"  99th:   {results['sim_p99']:.4f}")

    if empirical_sharpe is not None:
        pct_above = 100 * np.mean(results["simulated_sharpes"] >= empirical_sharpe)
        print(f"\nEmpirical Sharpe {empirical_sharpe:.4f} exceeds "
              f"{100 - pct_above:.1f}% of simulated distribution.")
        if empirical_sharpe > results["sim_p95"]:
            print("  → CONCLUSION: Empirical Sharpe > 95th pctile. Structural VRP edge confirmed.")
        elif empirical_sharpe > results["sim_p99"]:
            print("  → CONCLUSION: Empirical Sharpe > 99th pctile. Very strong structural edge.")
        else:
            print(f"  → CONCLUSION: Empirical Sharpe below 95th percentile. "
                  f"Cannot exclude model-driven explanation.")

    # Save results
    manual_dir().mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame({"simulated_sharpe": results["simulated_sharpes"]})
    if empirical_sharpe is not None:
        out_df["empirical_sharpe"] = empirical_sharpe
    out_df["sim_p95"] = results["sim_p95"]
    out_df["sim_p99"] = results["sim_p99"]
    csv_path = manual_dir() / f"{UNDERLYING}_monte_carlo_sharpe_distribution.csv"
    out_df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")


if __name__ == "__main__":
    main()
