import sys
import os

# ─── Layer-Awareness Override ───
if len(sys.argv) > 1:
    os.environ["UNDERLYING"] = sys.argv[1]

import copy
import pandas as pd
import numpy as np
from pathlib import Path
from _config import (
    PARAMS, UNDERLYING,
    research_parquet, volatility_table_parquet, garch_cond_vol_parquet,
    har_rv_parquet, hmm_regime_parquet, variance_swap_parquet,
    svi_deviation_parquet, volatility_skew_parquet,
    pairs_no_convergence_parquet,
    vrp_decomposition_parquet,
    backtest_dir, manual_dir,
)
import D_backtest_engine as _bt
from C1_vrp_decomposition import build_vrp_decomposition


# ── Strategy PARAMS overrides ─────────────────────────────────────────────


def build_layer1_params():
    """
    Layer 1: Raw ATM short straddle. No VRP gates, no regime filter.
    Truly naive baseline: every ATM straddle candidates gets traded.
    """
    p = copy.deepcopy(PARAMS)
    p["iv_rv_ratio_threshold"]  = None   # DISABLE VRP Gate
    p["har_rv_filter_enabled"]  = False  # DISABLE Forecast Gate
    p["hmm_max_regime"]         = None   # DISABLE Regime Block
    p["avoid_jump_regimes"]     = False  # DISABLE Jump Block
    p["pair_type_filter"]       = "straddle"
    p["regime_conditional"]     = False
    p["verbose"]                = False
    return p


def build_layer2_params():
    """
    Layer 2: VRP-Gated ATM straddle.
    Gates: IV/RV ratio > 1.2 AND HAR-RV overpricing (IV² > forecast).
    HMM filter DISABLED — regime block is Layer 3's distinguishing addition.
    """
    p = copy.deepcopy(PARAMS)
    p["pair_type_filter"]       = "straddle"
    p["iv_rv_ratio_threshold"]  = 1.2    # ENABLE VRP Gate
    p["har_rv_filter_enabled"]  = True   # ENABLE Forecast Gate
    p["hmm_max_regime"]         = None   # DISABLE Regime Block (distinction from L3)
    p["avoid_jump_regimes"]     = True
    p["regime_conditional"]     = False
    p["verbose"]                = False
    return p


def build_layer3_params():
    """
    Layer 3: VRP-Gated + HMM Regime Block.
    Gates: IV/RV ratio 1.2 + HAR-RV + HMM block regime 2.
    """
    p = build_layer2_params()
    p["hmm_max_regime"]     = 1       # Block regime 2 (high vol / crash)
    p["regime_conditional"] = False
    return p


STRATEGIES = {
    "Layer1_Raw_Straddle":     (build_layer1_params, pairs_no_convergence_parquet),
    "Layer2_VRP_Baseline":     (build_layer2_params, pairs_no_convergence_parquet),
    "Layer3_VRP_RegimeSwitch": (build_layer3_params, pairs_no_convergence_parquet),
}


def load_filter_tables():
    """Load all optional filter tables once, shared across strategy runs."""
    tables = {}

    vol_path = volatility_table_parquet()
    if vol_path.exists():
        df = pd.read_parquet(vol_path)
        df["date"] = pd.to_datetime(df["date"])
        tables["vol_df"] = df

    garch_path = garch_cond_vol_parquet()
    if garch_path.exists() and PARAMS.get("garch_max_cond_vol") is not None:
        df = pd.read_parquet(garch_path)
        df["date"] = pd.to_datetime(df["date"])
        tables["garch_df"] = df

    har_path = har_rv_parquet()
    if har_path.exists():
        df = pd.read_parquet(har_path)
        df["date"] = pd.to_datetime(df["date"])
        tables["har_df"] = df

    hmm_path = hmm_regime_parquet()
    if hmm_path.exists():
        df = pd.read_parquet(hmm_path)
        df["date"] = pd.to_datetime(df["date"])
        tables["hmm_df"] = df

    vs_path = variance_swap_parquet()
    if vs_path.exists():
        df = pd.read_parquet(vs_path)
        df["date"] = pd.to_datetime(df["date"])
        df["expiry_date"] = pd.to_datetime(df["expiry_date"])
        tables["var_swap_df"] = df

    svi_path = svi_deviation_parquet()
    if svi_path.exists():
        df = pd.read_parquet(svi_path)
        df["date"] = pd.to_datetime(df["date"])
        tables["svi_df"] = df

    skew_path = volatility_skew_parquet()
    if skew_path.exists() and PARAMS.get("vol_skew_min") is not None:
        df = pd.read_parquet(skew_path)
        df["date"] = pd.to_datetime(df["date"])
        tables["vol_skew_df"] = df

    return tables


def run_strategy(name, params_fn, data_path_fn, filter_tables, research_df):
    """Run a single strategy variant and return trades + daily stats."""
    print(f"\n{'='*60}\nRunning {name} — {UNDERLYING}\n{'='*60}")
    params = params_fn()
    data_path = data_path_fn()

    if not data_path.exists():
        print(f"  ERROR: Input parquet not found: {data_path}")
        print(f"  Ensure A5_build_vrp_pairs.py has been run for {UNDERLYING}.")
        return None, None

    df = _bt.load_data(data_path)
    # Truncate candidates to structural break cutoff
    df = _apply_date_cutoff(df, "date")
    print(f"  Loaded {len(df):,} candidate rows (post-cutoff) from {data_path.name}")

    iv_lookup = _bt.compute_iv_percentile_lookup(
        research_df, window_days=params["iv_percentile_window_days"]
    )

    trades, daily_stats = _bt.run_backtest_short(
        df, params, research_df,
        iv_lookup=iv_lookup,
        **filter_tables,
    )
    print(f"  Completed: {len(trades)} trades")
    return trades, daily_stats


def save_strategy_output(name, trades, daily_stats):
    """Save strategy trades and daily stats to strategy-specific subdirectory."""
    out_dir = backtest_dir() / name
    out_dir.mkdir(parents=True, exist_ok=True)

    if not trades:
        print(f"  No trades to save for {name}")
        return None

    trades_df = pd.DataFrame([t.__dict__ for t in trades])
    trades_path = out_dir / f"{UNDERLYING}_trades_{name}.parquet"
    trades_df.to_parquet(trades_path, index=False)

    daily_df = pd.DataFrame(daily_stats)
    daily_df.to_parquet(out_dir / f"{UNDERLYING}_daily_{name}.parquet", index=False)

    print(f"  Saved: {trades_path.name} ({len(trades_df)} trades)")
    return trades_path


def run_vrp_decomp(trades_path, strategy_name):
    """Run C1 VRP decomposition on strategy-specific trades file."""
    if trades_path is None or not Path(trades_path).exists():
        print(f"  Skipping VRP decomp — trades path not found: {trades_path}")
        return

    print(f"  Running VRP decomposition for {strategy_name}...")

    # vrp_decomposition_parquet is from _config, not D_backtest_engine
    base_out = vrp_decomposition_parquet()
    out_path = base_out.parent / (base_out.stem + f"_{strategy_name}" + base_out.suffix)

    try:
        build_vrp_decomposition(
            trades_path=Path(trades_path),
            vol_table_path=volatility_table_parquet(),
            var_swap_path=variance_swap_parquet(),
            research_path=research_parquet(),
            output_path=out_path,
        )
        # Quick validation of output
        vrp_df = pd.read_parquet(out_path)
        if "vrp_forward" in vrp_df.columns:
            vf = vrp_df["vrp_forward"].dropna()
            pct_pos = (vf > 0).mean() * 100
            print(f"  VRP decomp saved: {out_path.name}")
            print(f"  vrp_forward: n={len(vf)}, mean={vf.mean():.4f}, "
                  f"pct_positive={pct_pos:.1f}%")
        else:
            print(f"  WARNING: vrp_forward column missing from output")
    except Exception as e:
        print(f"  WARNING: VRP decomposition failed: {e}")
        import traceback
        traceback.print_exc()


def print_performance_summary(name, trades, daily_stats):
    """Print key performance metrics for quick comparison."""
    if not trades:
        print(f"  {name}: No trades")
        return

    pnl = [t.pnl_net for t in trades if hasattr(t, "pnl_net")]
    wins = sum(1 for p in pnl if p > 0)
    win_rate = wins / len(pnl) if pnl else 0
    total_pnl = sum(pnl)
    mean_pnl = np.mean(pnl)
    gross_win = sum(p for p in pnl if p > 0)
    gross_loss = abs(sum(p for p in pnl if p < 0))
    pf = gross_win / gross_loss if gross_loss > 0 else np.inf

    daily_df = pd.DataFrame(daily_stats)
    if "pnl" in daily_df.columns and len(daily_df) > 10:
        starting_cap = PARAMS["starting_capital"]
        if PARAMS.get("compounding_enabled", True) and "account_value" in daily_df.columns:
            prev_eq = daily_df["account_value"].shift(1).fillna(starting_cap)
            returns = daily_df["pnl"] / prev_eq
            eq_curve = daily_df["account_value"]
        else:
            returns = daily_df["pnl"] / starting_cap
            eq_curve = starting_cap + daily_df["pnl"].cumsum()
        sharpe = (returns.mean() / returns.std() * np.sqrt(252)
                  if returns.std() > 0 else 0)
        peak = eq_curve.cummax()
        drawdown = (eq_curve - peak) / peak
        max_dd = drawdown.min()
        calmar = (returns.mean() * 252) / abs(max_dd) if max_dd < 0 else 0
    else:
        sharpe = calmar = max_dd = 0

    print(f"\n  ── {name} ──")
    print(f"  Trades:      {len(pnl):,}")
    print(f"  Win Rate:    {win_rate*100:.1f}%")
    print(f"  Profit Factor: {pf:.3f}")
    print(f"  Total PnL:   INR {total_pnl:,.0f}")
    print(f"  Mean PnL:    INR {mean_pnl:,.0f}")
    print(f"  Sharpe:      {sharpe:.3f}")
    print(f"  Calmar:      {calmar:.3f}")
    print(f"  Max DD:      {max_dd*100:.1f}%")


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


if __name__ == "__main__":
    print(f"\n{'='*70}\nG2: MULTI-STRATEGY RUNNER — {UNDERLYING}\n{'='*70}")

    research_df = _bt.load_research_data(research_parquet())
    research_df = _apply_date_cutoff(research_df, "date")
    
    filter_tables = load_filter_tables()
    # Apply cutoff to filter tables
    for k in filter_tables:
        if isinstance(filter_tables[k], pd.DataFrame):
            filter_tables[k] = _apply_date_cutoff(filter_tables[k], "date")
            
    print(f"Loaded filter tables: {list(filter_tables.keys())}")

    all_results = {}
    for name, (params_fn, data_path_fn) in STRATEGIES.items():
        trades, daily_stats = run_strategy(
            name, params_fn, data_path_fn, filter_tables, research_df
        )
        if trades is not None:
            trades_path = save_strategy_output(name, trades, daily_stats)
            run_vrp_decomp(trades_path, name)
            print_performance_summary(name, trades, daily_stats)
            all_results[name] = {"trades": trades, "daily_stats": daily_stats}

    print(f"\n{'='*70}\nG2 COMPLETE — {UNDERLYING}\n{'='*70}")
    print("Run G3_strategy_comparison.py to generate aggregated comparison tables.")
