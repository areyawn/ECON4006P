import sys
import os

# ─── Layer-Awareness Override ───
if len(sys.argv) > 1:
    os.environ["UNDERLYING"] = sys.argv[1]

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _config import UNDERLYING, backtest_dir, manual_dir

UNDERLYINGS = ["NIFTY", "BANKNIFTY", "FINNIFTY"]
STRATEGIES  = ["Layer1_Raw_Straddle", "Layer2_VRP_Baseline", "Layer3_VRP_RegimeSwitch"]


def load_strategy_output(underlying, strategy_name):
    """Load trades and daily parquets for a given underlying + strategy."""
    path = backtest_dir(underlying) / strategy_name
    trades_file = path / f"{underlying}_trades_{strategy_name}.parquet"
    daily_file  = path / f"{underlying}_daily_{strategy_name}.parquet"
    vrp_file    = Path(str(backtest_dir(underlying) / strategy_name /
                   f"{underlying}_vrp_{strategy_name}.parquet"))

    trades = pd.read_parquet(trades_file) if trades_file.exists() else None
    daily  = pd.read_parquet(daily_file)  if daily_file.exists()  else None
    return trades, daily


def _apply_date_cutoff(df, underlying, date_col="entry_date"):
    """Truncate BANKNIFTY/FINNIFTY data at SEBI structural break."""
    from _config import get_backtest_end_date
    if underlying not in ["BANKNIFTY", "FINNIFTY"]:
        return df
    end = get_backtest_end_date(underlying)
    if end is None or df is None:
        return df
    df = df.copy()
    if date_col in df.columns:
        if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
            df[date_col] = pd.to_datetime(df[date_col])
        return df[df[date_col].dt.date <= end]
    return df


def compute_metrics(trades_df, daily_df, underlying, starting_capital=50_000_000):
    """Compute all performance metrics from trade and daily DataFrames."""
    if trades_df is None or len(trades_df) == 0:
        return {}
        
    trades_df = _apply_date_cutoff(trades_df, underlying, "entry_date")

    pnl = trades_df["pnl_net"].values
    wins = (pnl > 0).sum()
    gross_win  = pnl[pnl > 0].sum()
    gross_loss = abs(pnl[pnl < 0].sum())
    pf = gross_win / gross_loss if gross_loss > 0 else np.inf

    metrics = {
        "n_trades":     len(pnl),
        "win_rate":     wins / len(pnl) if len(pnl) > 0 else 0,
        "profit_factor": pf,
        "total_pnl":    pnl.sum(),
        "mean_pnl":     pnl.mean() if len(pnl) > 0 else 0,
        "median_pnl":   np.median(pnl) if len(pnl) > 0 else 0,
    }

    if daily_df is not None and "pnl" in daily_df.columns:
        # Exclude warmup period
        from _config import LIVE_TRADING_START
        _df = daily_df.copy()
        if "date" in _df.columns:
            _df["date"] = pd.to_datetime(_df["date"])
            _df = _df[_df["date"] >= pd.Timestamp(LIVE_TRADING_START)]
            # Truncate
            _df = _apply_date_cutoff(_df, underlying, "date")
        daily_pnl = _df["pnl"].fillna(0)
        returns   = daily_pnl / starting_capital
        if returns.std() > 0:
            metrics["sharpe"] = returns.mean() / returns.std() * np.sqrt(252)
        cum = (1 + returns).cumprod()
        peak = cum.cummax()
        dd = (cum - peak) / peak
        metrics["max_dd"]  = dd.min()
        metrics["calmar"]  = (returns.mean() * 252 / abs(dd.min())
                               if dd.min() < 0 else 0)

    # VRP capture metrics (if vrp_decomp merged into trades)
    if "vrp_forward" in trades_df.columns:
        vf = trades_df["vrp_forward"].dropna()
        metrics["mean_vrp_forward"]   = vf.mean()
        metrics["pct_vrp_positive"]   = (vf > 0).mean()
        # P&L linkage: correlation between vrp_forward and pnl_net
        merged = trades_df[["vrp_forward", "pnl_net"]].dropna()
        if len(merged) > 20:
            metrics["vrp_pnl_corr"] = merged.corr().iloc[0, 1]

    return metrics


def build_comparison_table(metric_grid):
    """
    metric_grid: dict of {(underlying, strategy): metrics_dict}
    Returns a multi-index DataFrame.
    """
    rows = []
    for (u, s), m in metric_grid.items():
        row = {"underlying": u, "strategy": s, **m}
        rows.append(row)
    df = pd.DataFrame(rows)
    return df


def plot_equity_curves(underlying, strategy_data, out_dir):
    """Plot equity curves for all strategies on one chart."""
    fig, ax = plt.subplots(figsize=(14, 6))
    colours = {"Layer1_Raw_Straddle": "grey",
               "Layer2_VRP_Baseline": "darkorange",
               "Layer3_VRP_RegimeSwitch": "green"}

    for strategy_name, (_, daily_df) in strategy_data.items():
        if daily_df is None or "pnl" not in daily_df.columns:
            continue
        dates = pd.to_datetime(daily_df.get("date", daily_df.index))
        cum_pnl = daily_df["pnl"].fillna(0).cumsum() + 50_000_000
        ax.plot(dates, cum_pnl / 1e7, label=strategy_name,
                color=colours.get(strategy_name, "grey"), linewidth=1.2)

    ax.set_title(f"{underlying}: Equity Curves — Strategy Comparison")
    ax.set_xlabel("Date"); ax.set_ylabel("Portfolio Value (₹Cr)")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / f"{underlying}_equity_curves.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    out_dir = manual_dir() / "G3_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    metric_grid = {}
    for u in UNDERLYINGS:
        strategy_data = {}
        for s in STRATEGIES:
            trades, daily = load_strategy_output(u, s)
            strategy_data[s] = (trades, daily)
            if trades is not None:
                m = compute_metrics(trades, daily, u)
                metric_grid[(u, s)] = m
                print(f"  {u} / {s}: {len(trades)} trades, "
                      f"Sharpe={m.get('sharpe', 0):.2f}, "
                      f"WR={m.get('win_rate', 0)*100:.1f}%")
        plot_equity_curves(u, strategy_data, out_dir)

    comparison_df = build_comparison_table(metric_grid)
    comparison_df.to_csv(out_dir / "strategy_comparison_all.csv", index=False)

    # Pivot for dissertation table format
    key_metrics = ["n_trades", "win_rate", "profit_factor", "sharpe",
                   "calmar", "max_dd", "total_pnl", "mean_vrp_forward",
                   "pct_vrp_positive", "vrp_pnl_corr"]
    for u in UNDERLYINGS:
        subset = comparison_df[comparison_df["underlying"] == u]
        pivot = subset.set_index("strategy")[
            [m for m in key_metrics if m in subset.columns]
        ].T
        pivot.to_csv(out_dir / f"{u}_comparison_pivot.csv")
        print(f"\n{'='*50}\n{u} Comparison:\n{pivot.to_string()}\n")
        
        # Add sample period notes (Step 5.2)
        if u == "BANKNIFTY":
            print("  Note: BANKNIFTY sample: Full weekly expiry coverage Jan 2020 – Nov 19, 2024. Monthly only from Nov 20, 2024.")
        elif u == "FINNIFTY":
            print("  Note: FINNIFTY sample: Weekly expiry coverage Jan 2021 – Nov 19, 2024. Monthly only from Nov 20, 2024.")
        elif u == "NIFTY":
            print("  Note: NIFTY sample: Full weekly expiry coverage Jan 2020 – Aug 31, 2025. Tuesday weekly from Sep 1, 2025.")

