"""
SCRIPT F4: WALK-FORWARD ANALYSIS (WFA)
---------------------------------------
Rolling walk-forward to evaluate out-of-sample robustness of the exit parameter.

Structure:
  - IS window:  18 months (anchored start, rolling end)
  - OOS window: 6 months
  - Step:       Roll forward by 6 months
  - Sweep param: profit_target_pct (primary exit driver)
  - Metric:     Annualised Sharpe on DAILY returns (not per-trade P&L)

Fixes vs prior version:
  1. Sweep param changed from iv_rv_ratio_threshold → profit_target_pct.
     The HAR threshold is a binary volume gate; varying it tells you nothing
     about OOS robustness of the actual edge. The exit structure (PT) is the
     parameter that most affects per-trade P&L distribution across time.
  2. Sharpe now computed on daily returns from daily_stats, not raw pnl_net
     per trade. Per-trade Sharpe mixes durations and ignores idle days.
  3. All shared data loaded once via load_all_shared_data() and passed through
     to avoid repeated I/O in the inner loop.
"""

import os
import sys
import copy

# ─── Layer-Awareness Override ───────────────────────────────────────────────
if len(sys.argv) > 1:
    os.environ["UNDERLYING"] = sys.argv[1]

import pandas as pd
import numpy as np
from pathlib import Path

import D_backtest_engine as bt
from _config import (
    PARAMS as _CFG_PARAMS,
    manual_dir,
    UNDERLYING,
    LIVE_TRADING_START
)

BASE_PARAMS = copy.deepcopy(_CFG_PARAMS)
BASE_PARAMS["verbose"] = False

# ── Walk-forward configuration ───────────────────────────────────────────────
# Sweep profit_target_pct — the primary exit parameter.
# stop_loss_pct is held fixed at the chosen config value.
SWEEP_PARAM  = "profit_target_pct"
TRAIN_VALS   = [25.0, 37.5, 50.0, 62.5, 75.0]
IS_MONTHS    = 18
OOS_MONTHS   = 6


def daily_sharpe(daily_stats, starting_capital):
    """
    Compute annualised Sharpe from daily_stats list returned by run_backtest_short.
    Uses daily P&L / account_value for compounding-aware returns.
    Returns np.nan if insufficient data.
    """
    if not daily_stats:
        return np.nan
    ddf = pd.DataFrame(daily_stats)
    if "date" not in ddf.columns or "pnl" not in ddf.columns:
        return np.nan
    ddf = ddf.set_index("date").sort_index()
    if len(ddf) < 5:
        return np.nan

    if "account_value" in ddf.columns:
        prev_eq = ddf["account_value"].shift(1).fillna(starting_capital)
        rets = ddf["pnl"] / prev_eq
    else:
        rets = ddf["pnl"] / starting_capital

    mu  = rets.mean()
    sig = rets.std()
    if sig == 0 or np.isnan(sig):
        return np.nan
    return float(mu / sig * np.sqrt(252))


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


def run_wfa():
    print("=" * 80)
    print(f"WALK-FORWARD ANALYSIS (WFA) — {UNDERLYING}")
    print(f"Sweep param : {SWEEP_PARAM}  values={TRAIN_VALS}")
    print(f"IS={IS_MONTHS}m  OOS={OOS_MONTHS}m  rolling")
    print("=" * 80)

    # ── Load all data once ───────────────────────────────────────────────────
    print("Loading shared data...")
    bundle = bt.load_all_shared_data(BASE_PARAMS)
    df          = bundle["df"]
    research_df = bundle["research_df"]
    iv_lookup   = bundle["iv_lookup"]
    vol_df      = bundle.get("vol_df")
    garch_df    = bundle.get("garch_df")
    har_df      = bundle.get("har_df")
    hmm_df      = bundle.get("hmm_df")
    var_swap_df = bundle.get("var_swap_df")
    svi_df      = bundle.get("svi_df")
    vol_skew_df = bundle.get("vol_skew_df")

    # Apply date cutoff to the pools before grouping
    df          = _apply_date_cutoff(df, "date")
    research_df = _apply_date_cutoff(research_df, "date")

    # Pre-group once — avoids O(N) groupby inside every backtest call
    df["_dk"]          = df["date"].dt.date
    research_df["_dk"] = research_df["date"].dt.date
    day_groups_conv = {d: g for d, g in df.groupby("_dk")}
    day_groups_res  = {d: g for d, g in research_df.groupby("_dk")}

    all_dates = sorted(df["date"].unique())
    start_date = pd.Timestamp(all_dates[0])
    end_date   = pd.Timestamp(all_dates[-1])
    
    live_start = pd.Timestamp(LIVE_TRADING_START)
    effective_start = max(start_date, live_start)
    print(f"Data range: {start_date.date()} → {end_date.date()}")
    print(f"Walk-forward starts from: {effective_start.date()} (pre-{LIVE_TRADING_START} is warmup)")

    starting_cap = BASE_PARAMS.get("starting_capital", 50_000_000)

    # ── Rolling windows ──────────────────────────────────────────────────────
    oos_results = []
    window_start = effective_start
    iteration = 0

    while True:
        # Anchored start, expanding Train, rolling OOS
        train_end = window_start + pd.DateOffset(months=IS_MONTHS) + pd.DateOffset(months=iteration * OOS_MONTHS)
        oos_start = train_end
        oos_end   = oos_start + pd.DateOffset(months=OOS_MONTHS)

        if oos_start > end_date:
            break

        print(f"\n{'─'*70}")
        print(f"IS : {window_start.date()} → {train_end.date()}")
        print(f"OOS: {oos_start.date()} → {oos_end.date()}")

        # Filter day_groups to IS window
        is_keys = {d for d in day_groups_conv
                   if window_start.date() <= d < train_end.date()}
        oos_keys = {d for d in day_groups_conv
                    if oos_start.date() <= d < oos_end.date()}

        if not is_keys or not oos_keys:
            print("  Skipping — insufficient data in window.")
            iteration += 1
            continue

        is_conv  = {d: day_groups_conv[d]  for d in is_keys}
        oos_conv = {d: day_groups_conv[d]  for d in oos_keys}
        is_res   = {d: day_groups_res[d]   for d in day_groups_res if d in is_keys}
        oos_res  = {d: day_groups_res[d]   for d in day_groups_res if d in oos_keys}

        # ── In-sample optimisation ───────────────────────────────────────────
        best_val    = None
        best_sharpe = -np.inf
        is_sharpes  = {}

        for val in TRAIN_VALS:
            p = {**BASE_PARAMS, SWEEP_PARAM: val}
            trades, daily = bt.run_backtest_short(
                is_conv, p, is_res,
                iv_lookup=iv_lookup, vol_df=vol_df, garch_df=garch_df,
                har_df=har_df, hmm_df=hmm_df, var_swap_df=var_swap_df,
                svi_df=svi_df, vol_skew_df=vol_skew_df,
            )
            sh = daily_sharpe(daily, starting_cap)
            is_sharpes[val] = sh
            flag = "  ←" if (sh is not None and not np.isnan(sh) and sh > best_sharpe) else ""
            print(f"  IS {SWEEP_PARAM}={val:5.1f}  Sharpe={sh:.3f}{flag}")
            if sh is not None and not np.isnan(sh) and sh > best_sharpe:
                best_sharpe = sh
                best_val = val

        if best_val is None:
            print("  No valid IS result — skipping window.")
            window_start += pd.DateOffset(months=OOS_MONTHS)
            continue

        print(f"  SELECTED: {SWEEP_PARAM}={best_val}  (IS Sharpe={best_sharpe:.3f})")

        # ── Out-of-sample evaluation ─────────────────────────────────────────
        p_oos = {**BASE_PARAMS, SWEEP_PARAM: best_val}
        trades_oos, daily_oos = bt.run_backtest_short(
            oos_conv, p_oos, oos_res,
            iv_lookup=iv_lookup, vol_df=vol_df, garch_df=garch_df,
            har_df=har_df, hmm_df=hmm_df, var_swap_df=var_swap_df,
            svi_df=svi_df, vol_skew_df=vol_skew_df,
        )

        oos_sh  = daily_sharpe(daily_oos, starting_cap)
        oos_pnl = sum(t.pnl_net for t in trades_oos) if trades_oos else 0

        print(f"  OOS: {len(trades_oos)} trades  P&L=₹{oos_pnl:,.0f}  Sharpe={oos_sh:.3f}")

        oos_results.append({
            "is_start":    window_start.date(),
            "is_end":      train_end.date(),
            "oos_start":   oos_start.date(),
            "oos_end":     oos_end.date(),
            "best_param":  best_val,
            "is_sharpe":   round(best_sharpe, 3),
            "oos_sharpe":  round(oos_sh, 3) if not np.isnan(oos_sh) else None,
            "oos_trades":  len(trades_oos),
            "oos_pnl":     round(oos_pnl, 0),
        })

        iteration += 1

    # ── Aggregate summary ────────────────────────────────────────────────────
    if not oos_results:
        print("\nNo OOS windows completed.")
        return

    print("\n" + "=" * 80)
    print("AGGREGATED OOS PERFORMANCE")
    print("=" * 80)

    res_df = pd.DataFrame(oos_results)
    print(res_df.to_string(index=False))

    total_pnl    = res_df["oos_pnl"].sum()
    total_trades = res_df["oos_trades"].sum()
    valid_sh     = res_df["oos_sharpe"].dropna()
    mean_oos_sh  = valid_sh.mean()
    pos_windows  = (valid_sh > 0).sum()
    n_windows    = len(valid_sh)

    if n_windows > 0:
        print(f"\nTotal OOS P&L    : ₹{total_pnl:,.0f}")
        print(f"Total OOS Trades : {total_trades}")
        print(f"Mean OOS Sharpe  : {mean_oos_sh:.3f}")
        print(f"Positive windows : {pos_windows}/{n_windows}  ({100*pos_windows/n_windows:.0f}%)")

    # IS→OOS Sharpe degradation
    valid_both = res_df.dropna(subset=["oos_sharpe"])
    if len(valid_both) > 0:
        is_mean  = valid_both["is_sharpe"].mean()
        oos_mean = valid_both["oos_sharpe"].mean()
        degrad   = (oos_mean - is_mean) / abs(is_mean) * 100 if is_mean != 0 else np.nan
        print(f"Mean IS Sharpe   : {is_mean:.3f}")
        print(f"IS→OOS degradation: {degrad:+.1f}%")

    # Most frequently selected parameter
    mode_param = res_df["best_param"].mode().iloc[0] if not res_df.empty else None
    print(f"Most-selected param: {SWEEP_PARAM}={mode_param}")

    out_path = manual_dir() / f"{UNDERLYING}_wfa_results.csv"
    manual_dir().mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_path, index=False)
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    run_wfa()
