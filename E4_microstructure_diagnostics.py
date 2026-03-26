import sys
import os

# ─── Layer-Awareness Override ───
if len(sys.argv) > 1:
    os.environ["UNDERLYING"] = sys.argv[1]

import numpy as np
import pandas as pd
from pathlib import Path

# Allow sys.argv[2] to override the research file or provide a custom base dir
# But for this script, we'll keep it simple and just set the environment.


# ─────────────────────────────────────────────────────────────────────────────
# 1. Opening Auction Distortions
# ─────────────────────────────────────────────────────────────────────────────

def analyse_opening_distortion(research_df: pd.DataFrame, open_minutes: int = 5) -> pd.DataFrame:
    """
    Flag bars in the first `open_minutes` minutes of each trading day.
    Returns summary of IV and spread behaviour in opening window vs. rest of day.
    """
    df = research_df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    df["minutes_since_open"] = df.groupby("date")["datetime"].transform(
        lambda x: (x - x.min()).dt.total_seconds() / 60
    )
    df["is_opening"] = df["minutes_since_open"] < open_minutes

    rows = []
    for grp_name, grp in [("Opening (first 5min)", df[df["is_opening"]]),
                           ("Rest of day", df[~df["is_opening"]])]:
        stats = {"period": grp_name, "n_bars": len(grp)}
        for col in ["iv", "close"]:
            if col in grp.columns:
                stats[f"{col}_mean"] = grp[col].mean()
                stats[f"{col}_std"]  = grp[col].std()
        rows.append(stats)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Data Quality: Put-Call Parity Consistency Check
# ─────────────────────────────────────────────────────────────────────────────

def compute_parity_error_series(research_df: pd.DataFrame) -> pd.DataFrame:
    """
    Time-series of mean absolute put-call parity error per day.
    Used as a data quality diagnostic: spikes indicate stale quotes,
    corrupted underlying_close values, or illiquid strikes.

    No-arbitrage parity: C - P = S·e^{-qT} - K·e^{-rT}
    Parity error = (C - P) - (S·e^{-qT} - K·e^{-rT})
    """
    from _config import RISK_FREE_RATE, DIVIDEND_YIELD

    df = research_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["strike_price"]     = pd.to_numeric(df["strike_price"], errors="coerce")
    df["close"]            = pd.to_numeric(df["close"], errors="coerce")
    df["underlying_close"] = pd.to_numeric(df["underlying_close"], errors="coerce")
    df["days_to_expiry"]   = pd.to_numeric(df.get("days_to_expiry", 1), errors="coerce").clip(lower=0.5)
    df["T"] = df["days_to_expiry"] / 365.0

    calls = df[df["right"].str.upper() == "CALL"][
        ["date", "datetime", "strike_price", "close", "T"]
    ].rename(columns={"close": "c_price"})

    puts = df[df["right"].str.upper() == "PUT"][
        ["date", "datetime", "strike_price", "close", "underlying_close", "T"]
    ].rename(columns={"close": "p_price"})

    merged = calls.merge(puts, on=["date", "datetime", "strike_price", "T"], how="inner")
    if len(merged) == 0:
        return pd.DataFrame(columns=["date", "mean_parity_error", "std_parity_error"])

    # No-arbitrage forward: C - P = S·e^{-qT} - K·e^{-rT}
    S_disc = merged["underlying_close"] * np.exp(-DIVIDEND_YIELD * merged["T"])
    K_disc = merged["strike_price"] * np.exp(-RISK_FREE_RATE * merged["T"])
    merged["parity_error"] = (merged["c_price"] - merged["p_price"]) - (S_disc - K_disc)

    daily = merged.groupby("date")["parity_error"].agg(
        mean_parity_error="mean",
        std_parity_error="std",
        n_pairs="count",
    ).reset_index()
    return daily


# ─────────────────────────────────────────────────────────────────────────────
# 3. Strike Liquidity Clustering
# ─────────────────────────────────────────────────────────────────────────────

def analyse_strike_liquidity(research_df: pd.DataFrame, step: int = 50) -> pd.DataFrame:
    """
    Compute mean volume and open interest by distance from ATM in step-size units.
    This provides a true measure of liquidity clustering across the option chain.
    """
    df = research_df.copy()
    df["strike_price"]     = pd.to_numeric(df.get("strike_price", np.nan), errors="coerce")
    df["underlying_close"] = pd.to_numeric(df.get("underlying_close", np.nan), errors="coerce")
    df["close"]            = pd.to_numeric(df.get("close", np.nan), errors="coerce")
    df["volume"]           = pd.to_numeric(df.get("volume", np.nan), errors="coerce")
    df["open_interest"]    = pd.to_numeric(df.get("open_interest", np.nan), errors="coerce")
    
    df = df.dropna(subset=["strike_price", "underlying_close", "close"])
    df["atm_strike"] = (df["underlying_close"] / step).round() * step
    df["atm_dist_steps"] = ((df["strike_price"] - df["atm_strike"]) / step).round().astype(int)

    liquidity = (
        df.groupby("atm_dist_steps")
        .agg(
            mean_volume=("volume", "mean"),
            mean_oi=("open_interest", "mean"),
            mean_price=("close", "mean"),
            n_obs=("close", "count"),
        )
        .reset_index()
    )
    return liquidity.sort_values("atm_dist_steps")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Slippage Stress Test
# ─────────────────────────────────────────────────────────────────────────────

def slippage_stress(trades_df: pd.DataFrame, slippage_bps_list=None) -> pd.DataFrame:
    """
    Re-compute net P&L and Sharpe under conservative slippage scenarios.
    Slippage is applied as additional cost on entry + exit notional.

    Parameters
    ----------
    trades_df          : trades parquet (must have pnl_net, entry_premium_total, pnl_gross)
    slippage_bps_list  : list of additional slippage in bps to test

    Returns DataFrame with columns: slippage_bps, total_pnl, sharpe_proxy, win_rate
    """
    if slippage_bps_list is None:
        slippage_bps_list = [0, 5, 10, 20]

    df = trades_df.copy()
    if "notional" in df.columns:
        df["entry_premium_total"] = df["notional"]

    rows = []
    for bps in slippage_bps_list:
        slip_factor = bps / 10000
        # Additional cost = entry_premium_total * slip_factor * 2 (in and out)
        extra_cost = df["entry_premium_total"].fillna(0) * slip_factor * 2
        adj_pnl = df["pnl_net"] - extra_cost
        total_pnl = adj_pnl.sum()
        wins = (adj_pnl > 0).sum()
        win_rate = 100 * wins / len(adj_pnl) if len(adj_pnl) > 0 else 0
        # Sharpe proxy: use daily aggregation
        if "entry_date" in df.columns:
            daily = df.copy()
            daily["adj_pnl"] = adj_pnl
            daily["entry_date"] = pd.to_datetime(daily["entry_date"]).dt.normalize()
            daily_pnl = daily.groupby("entry_date")["adj_pnl"].sum()
            sharpe = (daily_pnl.mean() / daily_pnl.std() * np.sqrt(252)) if daily_pnl.std() > 0 else 0
        else:
            sharpe = np.nan
        rows.append({"slippage_bps": bps, "total_pnl": total_pnl, "sharpe": sharpe, "win_rate": win_rate})
    return pd.DataFrame(rows)

# ─────────────────────────────────────────────────────────────────────────────
# 5. Effective Spread Estimator (VRP Execution Cost Diagnostic)
# ─────────────────────────────────────────────────────────────────────────────

def compute_effective_spread(research_df: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate effective half-spread per option bar using the high-low range proxy:
        effective_half_spread = (high - low) / (2 * close)

    Returns daily summary stratified by time-of-day bucket and moneyness.
    This measures the execution cost that erodes the theoretical VRP.
    """
    df = research_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    for col in ["high", "low", "close", "underlying_close", "strike_price"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["high", "low", "close"])
    df = df[df["close"] > 0]

    df["effective_half_spread"] = (df["high"] - df["low"]) / (2 * df["close"])

    # Time bucket
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["hour"] = df["datetime"].dt.hour
    df["time_bucket"] = pd.cut(
        df["hour"], bins=[9, 10, 12, 14, 16],
        labels=["09-10 (Open)", "10-12 (Mid-AM)", "12-14 (Mid-PM)", "14-16 (Close)"],
        right=False,
    )

    # Moneyness bucket
    if "underlying_close" in df.columns and "strike_price" in df.columns:
        df["moneyness_pct"] = ((df["strike_price"] - df["underlying_close"]) / df["underlying_close"]).abs() * 100
        df["moneyness_bucket"] = pd.cut(
            df["moneyness_pct"], bins=[0, 1, 3, 5, 100],
            labels=["ATM (<1%)", "Near (1-3%)", "OTM (3-5%)", "Deep OTM (>5%)"],
        )

    # Daily aggregate
    daily = df.groupby("date")["effective_half_spread"].agg(
        mean_spread="mean", median_spread="median", p95_spread=lambda x: x.quantile(0.95),
    ).reset_index()

    # By time bucket
    by_time = df.groupby("time_bucket", observed=True)["effective_half_spread"].agg(
        mean_spread="mean", median_spread="median", n_obs="count",
    ).reset_index()

    # By moneyness
    by_moneyness = pd.DataFrame()
    if "moneyness_bucket" in df.columns:
        by_moneyness = df.groupby("moneyness_bucket", observed=True)["effective_half_spread"].agg(
            mean_spread="mean", median_spread="median", n_obs="count",
        ).reset_index()

    return daily, by_time, by_moneyness


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def _apply_date_cutoff(df, date_col="entry_date"):
    """Truncate BANKNIFTY/FINNIFTY data at SEBI structural break (2024-11-19)."""
    from _config import get_backtest_end_date
    end = get_backtest_end_date()
    if end is None or df is None:
        return df
    df = df.copy()
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
        return df[df[date_col].dt.date <= end]
    return df


def load_trades(tp):
    if not tp.exists():
        return None
    df = pd.read_parquet(tp)
    df = _apply_date_cutoff(df)
    return df


def main():
    """Run all microstructure diagnostics for configured underlying."""
    from _config import research_parquet, trades_short_parquet, manual_dir, UNDERLYING

    rp = research_parquet()
    tp = trades_short_parquet()
    if not rp.exists():
        print(f"Research parquet not found: {rp}. Run A3_compute_greeks_iv.py first.")
        return

    print(f"\nMicrostructure Diagnostics — {UNDERLYING}")
    print("=" * 60)

    research_df = pd.read_parquet(rp)
    
    # Ensure date columns are datetime
    for c in ["date", "datetime"]:
        if c in research_df.columns and not pd.api.types.is_datetime64_any_dtype(research_df[c]):
            research_df[c] = pd.to_datetime(research_df[c])
    
    # If research_df is loaded, apply cutoff
    if research_df is not None:
        from _config import get_backtest_end_date
        end = get_backtest_end_date()
        if end is not None:
            research_df = research_df[research_df['date'].dt.date <= pd.Timestamp(end).date()]

    print(f"Research rows: {len(research_df):,}")

    # 1. Opening distortion
    print("\n1. Opening Auction Distortions")
    od = analyse_opening_distortion(research_df, open_minutes=5)
    print(od.to_string(index=False))

    # 2. Data Quality: Put-Call Parity Consistency
    print("\n2. Data Quality: Put-Call Parity Consistency")
    pl = compute_parity_error_series(research_df)
    if len(pl) > 0:
        print(f"   Mean daily parity error: {pl['mean_parity_error'].mean():.4f}")
        print(f"   Std daily parity error:  {pl['std_parity_error'].mean():.4f}")
        spike_days = pl[pl["mean_parity_error"].abs() > pl["mean_parity_error"].abs().quantile(0.95)]
        print(f"   High parity error days (>95th pctile): {len(spike_days)}")

    # 3. Strike liquidity
    print("\n3. Strike Liquidity Clustering")
    sl = analyse_strike_liquidity(research_df)
    print(sl[sl["n_obs"] > 10].to_string(index=False))

    # 4. Slippage stress
    if tp.exists():
        print("\n4. Slippage Stress Tests")
        trades_df = pd.read_parquet(tp)
        stress = slippage_stress(trades_df)
        print(stress.to_string(index=False))
    else:
        stress = pd.DataFrame()
        print("Trades file not found. Skipping slippage stress. Run D_backtest_engine.py first.")

    # 5. Effective Spread (Execution Cost Diagnostic)
    print("\n5. Effective Spread Estimator")
    daily_spread, spread_by_time, spread_by_moneyness = compute_effective_spread(research_df)
    if len(daily_spread) > 0:
        print(f"   Overall mean half-spread: {daily_spread['mean_spread'].mean():.4f}")
        print(f"   Overall 95th pctile:      {daily_spread['p95_spread'].mean():.4f}")
        print("\n   By Time of Day:")
        print(spread_by_time.to_string(index=False))
        if len(spread_by_moneyness) > 0:
            print("\n   By Moneyness:")
            print(spread_by_moneyness.to_string(index=False))
        daily_spread.to_csv(manual_dir() / f"{UNDERLYING}_effective_spread_daily.csv", index=False)
        spread_by_time.to_csv(manual_dir() / f"{UNDERLYING}_effective_spread_by_time.csv", index=False)
        if len(spread_by_moneyness) > 0:
            spread_by_moneyness.to_csv(manual_dir() / f"{UNDERLYING}_effective_spread_by_moneyness.csv", index=False)

    # Save outputs
    manual_dir().mkdir(parents=True, exist_ok=True)
    if len(pl) > 0:
        pl.to_csv(manual_dir() / f"{UNDERLYING}_parity_error_series.csv", index=False)
    if len(stress) > 0:
        stress.to_csv(manual_dir() / f"{UNDERLYING}_slippage_stress.csv", index=False)
    if len(sl) > 0:
        sl.to_csv(manual_dir() / f"{UNDERLYING}_strike_liquidity.csv", index=False)
    print(f"\nOutputs saved to {manual_dir()}/")


if __name__ == "__main__":
    main()
