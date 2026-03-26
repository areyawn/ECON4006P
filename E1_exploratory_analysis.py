import sys
import os
from pathlib import Path

# ─── Layer-Awareness Override ───
# Usage: python E1_exploratory_analysis.py BANKNIFTY [optional_trades_parquet]
if len(sys.argv) > 1:
    os.environ["UNDERLYING"] = sys.argv[1]

import pandas as pd
import numpy as np
from _config import trades_short_parquet, volatility_table_parquet, backtest_dir, manual_dir, garch_cond_vol_parquet, UNDERLYING

# Allow sys.argv[2] to override the trades file (for sweep/layer analysis)
if len(sys.argv) > 2:
    TRADES_FILE = Path(sys.argv[2])
else:
    from _config import trades_short_parquet
    TRADES_FILE = trades_short_parquet()

VOL_FILE = volatility_table_parquet()
OUTPUT_DIR = backtest_dir()
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)


def _apply_date_cutoff(df, date_col="entry_date"):
    """Truncate BANKNIFTY/FINNIFTY data at SEBI structural break (2024-11-19)."""
    from _config import get_backtest_end_date
    end = get_backtest_end_date()
    if end is None or df is None:
        return df
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    return df[df[date_col].dt.date <= end]


def load_trades():
    if not TRADES_FILE.exists():
        print(f"Trades file not found: {TRADES_FILE}. Run D_backtest_engine.py first.")
        return None
    df = pd.read_parquet(TRADES_FILE)
    for c in ["entry_datetime", "exit_datetime", "entry_date", "exit_date"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    df = _apply_date_cutoff(df)   # ← add this line before return df
    return df


def add_dte_bucket(df):
    if "entry_date" not in df.columns or "entry_expiry" not in df.columns:
        return df
    df = df.copy()
    if "entry_expiry" not in df.columns:
        return df
    df["entry_expiry"] = pd.to_datetime(df["entry_expiry"], errors="coerce")
    df["expiry_dist_days"] = (df["entry_expiry"] - df["entry_date"]).dt.days
    df["dte_bucket"] = pd.cut(
        df["expiry_dist_days"],
        bins=[-1, 0, 2, 4, 100],
        labels=["0-DTE-Expiry", "1-2-DTE-Expiry", "3-4-DTE-Expiry", "5+-DTE-Expiry"],
    )
    return df


def add_holding_minutes(df):
    df = df.copy()
    df["holding_minutes"] = (df["exit_datetime"] - df["entry_datetime"]).dt.total_seconds() / 60
    return df


def add_entry_hour(df):
    """Add entry hour for time-of-day analysis."""
    df = df.copy()
    df["entry_hour"] = pd.to_datetime(df["entry_datetime"]).dt.hour
    return df


def add_moneyness_bucket(df):
    """Add moneyness bucket for moneyness analysis."""
    df = df.copy()
    if "call_strike" in df.columns and "put_strike" in df.columns:
        # Use width as proxy for moneyness
        df["width_pts"] = (df["call_strike"] - df["put_strike"]).abs()
        df["moneyness_bucket"] = pd.cut(
            df["width_pts"],
            bins=[-1, 0, 50, 100, 200, 10000],
            labels=["ATM", "Near-ATM (≤50)", "50-100", "100-200", "200+"],
        )
    return df


def add_theta_gamma_ratio(df):
    """Add theta/gamma ratio at entry."""
    df = df.copy()
    if "entry_theta_pair" in df.columns and "entry_gamma_pair" in df.columns:
        with np.errstate(divide="ignore", invalid="ignore"):
            df["theta_gamma_ratio"] = df["entry_theta_pair"].abs() / df["entry_gamma_pair"].replace(0, np.nan)
        df["theta_gamma_bucket"] = pd.cut(
            df["theta_gamma_ratio"],
            bins=[0, 10, 50, 100, 500, np.inf],
            labels=["<10", "10-50", "50-100", "100-500", "500+"],
        )
    return df


def compute_streaks(series):
    """Compute consecutive win/loss streaks."""
    wins = series > 0
    streaks = []
    current_streak = 0
    current_type = None
    for w in wins:
        if w == current_type:
            current_streak += 1
        else:
            if current_type is not None:
                streaks.append(("win" if current_type else "loss", current_streak))
            current_type = w
            current_streak = 1
    if current_type is not None:
        streaks.append(("win" if current_type else "loss", current_streak))
    return streaks

def compute_intraday_decay_profile(trades_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute average P&L by minutes-since-entry to reveal intraday theta decay profile.
    Requires entry_datetime and exit_datetime columns.
    """
    df = trades_df.copy()
    df["entry_datetime"] = pd.to_datetime(df["entry_datetime"])
    df["exit_datetime"]  = pd.to_datetime(df["exit_datetime"])
    df["holding_minutes"] = (df["exit_datetime"] - df["entry_datetime"]).dt.total_seconds() / 60

    # Bucket by holding time
    bins = [0, 15, 30, 60, 120, 180, 240, 360]
    labels_hold = ["0-15m", "15-30m", "30-60m", "1-2h", "2-3h", "3-4h", "4h+"]
    df["hold_bucket"] = pd.cut(df["holding_minutes"], bins=bins, labels=labels_hold, right=True)

    profile = df.groupby("hold_bucket", observed=True).agg(
        n_trades=("pnl_net", "count"),
        mean_pnl=("pnl_net", "mean"),
        win_rate=("pnl_net", lambda x: (x > 0).mean() * 100),
        mean_pnl_pct=("pnl_pct", "mean"),
    ).round(2)

    return profile


def _group_stats(df, group_col, label):
    """Generic grouped performance stats."""
    if group_col not in df.columns:
        return
    print(f"\n{label}")
    grp = df.groupby(group_col, observed=True).agg(
        trades=("pnl_net", "count"),
        total_pnl=("pnl_net", "sum"),
        mean_pnl=("pnl_net", "mean"),
        win_rate=("pnl_net", lambda x: (x > 0).mean() * 100),
    ).round(2)
    print(grp.to_string())


def run_exploratory():
    df = load_trades()
    if df is None or len(df) == 0:
        return
    df = add_holding_minutes(df)
    df = add_entry_hour(df)
    df = add_moneyness_bucket(df)
    df = add_theta_gamma_ratio(df)
    if "entry_expiry" in df.columns:
        df = add_dte_bucket(df)

    print("\n" + "=" * 80)
    print("EXPLORATORY ANALYSIS (SHORT STRADDLE)")
    print("=" * 80)

    # 1. R_pct distribution
    print("\n1. R_pct distribution")
    print(df["pnl_pct"].describe().to_string())

    # 2. Exit reasons
    print("\n2. Exit reasons")
    print(df["exit_reason"].value_counts().to_string())

    # 3. Holding time
    print("\n3. Holding time (minutes)")
    print(df["holding_minutes"].describe().to_string())

    # 4. DTE bucket
    if "dte_bucket" in df.columns:
        _group_stats(df, "dte_bucket", "4. Performance by DTE bucket")

    # 5. Vol tercile merge
    vol_df = None
    merge = df.copy()
    if VOL_FILE.exists():
        vol_df = pd.read_parquet(VOL_FILE)
        vol_df["date"] = pd.to_datetime(vol_df["date"])
        merge["entry_date_norm"] = pd.to_datetime(df["entry_date"]).dt.normalize()
        vol_df["date_norm"] = vol_df["date"].dt.normalize()
        # Drop pre-existing vol columns from trades to avoid suffix collisions
        for c in ["rv_tercile", "jump_flag", "rv_early"]:
            if c in merge.columns:
                merge = merge.drop(columns=[c])
        merge = merge.merge(
            vol_df[["date_norm", "rv_tercile", "jump_flag", "rv_early"]],
            left_on="entry_date_norm",
            right_on="date_norm",
            how="left",
        )
        if "rv_tercile" in merge.columns:
            _group_stats(merge, "rv_tercile", "5. Performance by RV tercile (0=low, 1=mid, 2=high)")
        if "jump_flag" in merge.columns:
            _group_stats(merge, "jump_flag", "6. Performance: jump vs non-jump days")

    # 6b. GARCH conditional vol tercile (NEW)
    garch_path = garch_cond_vol_parquet()
    if garch_path.exists():
        garch_df = pd.read_parquet(garch_path)
        garch_df["date"] = pd.to_datetime(garch_df["date"]).dt.normalize()
        # Handle naming mismatch: cond_vol vs cond_vol_garch
        cv_col = "cond_vol" if "cond_vol" in garch_df.columns else "cond_vol_garch"
        if cv_col in garch_df.columns:
            valid_cv = garch_df[cv_col].dropna()
        if len(valid_cv) > 3:
            garch_df["garch_tercile"] = pd.qcut(
                garch_df[cv_col].rank(method="first"), 3, labels=[0, 1, 2]
            ).astype(float)
            merge = merge.merge(
                garch_df[["date", "garch_tercile"]].rename(columns={"date": "entry_date_norm"}),
                on="entry_date_norm",
                how="left",
            )
            _group_stats(merge, "garch_tercile", "6b. Performance by GARCH cond. vol tercile (0=low, 1=mid, 2=high)")
    else:
        print("\n6b. GARCH data not found — run garch_volatility.py first")

    # 6c. VRP quantile performance (NEW)
    if vol_df is not None and "vrp_proxy" in vol_df.columns:
        vrp_valid = vol_df["vrp_proxy"].dropna()
        if len(vrp_valid) > 3:
            vol_df["vrp_quantile"] = pd.qcut(
                vol_df["vrp_proxy"].rank(method="first"), 3, labels=["Low", "Mid", "High"]
            )
            merge = merge.merge(
                vol_df[["date_norm", "vrp_quantile"]],
                left_on="entry_date_norm",
                right_on="date_norm",
                how="left",
                suffixes=("", "_vrp"),
            )
            _group_stats(merge, "vrp_quantile", "6c. Performance by VRP quantile (Low=cheap vol, High=rich vol)")

    # 7. P&L by month
    print("\n7. P&L by month (first trade entry_date)")
    df["entry_month"] = pd.to_datetime(df["entry_date"]).dt.to_period("M")
    by_month = df.groupby("entry_month").agg(
        trades=("pnl_net", "count"),
        total_pnl=("pnl_net", "sum"),
    ).round(2)
    print(by_month.to_string())

    # 8. Equity/drawdown
    cum = df["pnl_net"].cumsum()
    dd = cum - cum.cummax()
    print("\n8. Equity / drawdown summary")
    print(f"   Cumulative P&L end:  ₹{cum.iloc[-1]:,.2f}")
    print(f"   Max drawdown:        ₹{dd.min():,.2f}")

    # 9. Time-of-day analysis (NEW)
    _group_stats(df, "entry_hour", "9. Performance by entry hour")

    # 10. Moneyness analysis (NEW)
    _group_stats(df, "moneyness_bucket", "10. Performance by moneyness bucket")

    # 11. Theta/Gamma ratio analysis (NEW)
    if "theta_gamma_bucket" in df.columns:
        _group_stats(df, "theta_gamma_bucket", "11. Performance by theta/gamma ratio at entry")

    # 12. Stop-loss depth analysis (NEW)
    print("\n12. Stop-loss trade depth analysis")
    stops = df[df["exit_reason"] == "stop_loss"]
    if len(stops) > 0:
        print(f"   Stop-loss trades: {len(stops)}")
        print(f"   Mean pnl_pct:     {stops['pnl_pct'].mean():.2f}%")
        print(f"   Median pnl_pct:   {stops['pnl_pct'].median():.2f}%")
        print(f"   Min pnl_pct:      {stops['pnl_pct'].min():.2f}%")
        print(f"   Max pnl_pct:      {stops['pnl_pct'].max():.2f}%")
    else:
        print("   No stop-loss trades.")

    # 13. Win/Loss streaks (NEW)
    print("\n13. Consecutive win/loss streaks")
    streaks = compute_streaks(df["pnl_net"])
    if streaks:
        win_streaks = [s[1] for s in streaks if s[0] == "win"]
        loss_streaks = [s[1] for s in streaks if s[0] == "loss"]
        print(f"   Max win streak:   {max(win_streaks) if win_streaks else 0}")
        print(f"   Max loss streak:  {max(loss_streaks) if loss_streaks else 0}")
        print(f"   Avg win streak:   {np.mean(win_streaks):.1f}" if win_streaks else "   Avg win streak:   N/A")
        print(f"   Avg loss streak:  {np.mean(loss_streaks):.1f}" if loss_streaks else "   Avg loss streak:  N/A")

    # 14. Win rate by exit reason (NEW)
    print("\n14. Win rate by exit reason")
    for reason in df["exit_reason"].unique():
        subset = df[df["exit_reason"] == reason]
        wr = (subset["pnl_net"] > 0).mean() * 100
        avg_pnl = subset["pnl_net"].mean()
        print(f"   {reason:25s}: {len(subset):5d} trades, WR={wr:.1f}%, avg P&L=₹{avg_pnl:,.2f}")

    # 15. Profit target hit analysis (NEW)
    print("\n15. Profit target hits vs potential (soft/hard exits could have been targets)")
    for reason in ["soft_exit_positive", "hard_exit", "eod_force_close"]:
        subset = df[df["exit_reason"] == reason]
        if len(subset) > 0:
            above_target = (subset["pnl_pct"] >= 3.0).sum()
            print(f"   {reason}: {len(subset)} trades, {above_target} had pnl_pct >= 3%")

    # Write summary
    out_path = manual_dir() / f"{UNDERLYING}_exploratory_short_summary.txt"
    manual_dir().mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write(f"Exploratory analysis summary (short straddle) [{UNDERLYING}]\n")
        f.write("=" * 60 + "\n")
        f.write(df["pnl_pct"].describe().to_string() + "\n")
        f.write("\nExit reasons:\n" + df["exit_reason"].value_counts().to_string() + "\n")
        f.write(f"\nCumulative P&L: ₹{cum.iloc[-1]:,.2f}\n")
        f.write(f"Max drawdown: ₹{dd.min():,.2f}\n")
        f.write(f"Win rate: {(df['pnl_net'] > 0).mean() * 100:.2f}%\n")
        f.write(f"Total trades: {len(df)}\n")
    # Holding days strictly for verification (should be 0)
    df["holding_days"] = (df["exit_date"] - df["entry_date"]).dt.days
    print("\n16. Holding time (days) - Verify Intraday Only")
    print(df["holding_days"].value_counts())

    # 17. Intraday Decay Profile (VRP theta decay curve)
    print("\n17. Intraday P&L Decay Profile (by holding time)")
    decay = compute_intraday_decay_profile(df)
    print(decay.to_string())
    def local_export_group(data, group_col, filename):
        if group_col not in data.columns: return
        tbl = data.groupby(group_col, observed=True).agg(
            trades=("pnl_net", "count"), total_pnl=("pnl_net", "sum"),
            mean_pnl=("pnl_net", "mean"), median_pnl=("pnl_net", "median"),
            win_rate=("pnl_net", lambda x: (x > 0).mean() * 100),
            mean_pnl_pct=("pnl_pct", "mean")).round(2)
        tbl.to_csv(manual_dir() / "stratified_tables" / filename)
        print(f"   Saved: {filename}")
        
    local_export_group(df.assign(
        hold_bucket=pd.cut(
            df["holding_minutes"],
            bins=[0, 15, 30, 60, 120, 180, 240, 360],
            labels=["0-15m", "15-30m", "30-60m", "1-2h", "2-3h", "3-4h", "4h+"],
            right=True,
        )
    ), "hold_bucket", f"{UNDERLYING}_perf_by_holding_time.csv")

    # ─── 18. STRUCTURED CSV EXPORTS FOR DISSERTATION ───
    print("\n18. Exporting stratified tables as CSVs...")
    idx = UNDERLYING  # e.g. NIFTY, BANKNIFTY, FINNIFTY
    csv_dir = manual_dir() / "stratified_tables"
    csv_dir.mkdir(parents=True, exist_ok=True)

    def _export_group(data, group_col, filename):
        if group_col not in data.columns:
            return
        tbl = data.groupby(group_col, observed=True).agg(
            trades=("pnl_net", "count"),
            total_pnl=("pnl_net", "sum"),
            mean_pnl=("pnl_net", "mean"),
            median_pnl=("pnl_net", "median"),
            win_rate=("pnl_net", lambda x: (x > 0).mean() * 100),
            mean_pnl_pct=("pnl_pct", "mean"),
        ).round(2)
        tbl.to_csv(csv_dir / filename)
        print(f"   Saved: {filename}")

    _export_group(df,    "dte_bucket",        f"{idx}_perf_by_dte_bucket.csv")
    _export_group(merge, "rv_tercile",         f"{idx}_perf_by_rv_tercile.csv")
    _export_group(merge, "jump_flag",           f"{idx}_perf_by_jump_flag.csv")
    _export_group(merge, "garch_tercile",       f"{idx}_perf_by_garch_tercile.csv")
    _export_group(merge, "vrp_quantile",        f"{idx}_perf_by_vrp_quantile.csv")
    _export_group(df,    "entry_hour",          f"{idx}_perf_by_entry_hour.csv")
    _export_group(df,    "moneyness_bucket",    f"{idx}_perf_by_moneyness_bucket.csv")
    _export_group(df,    "theta_gamma_bucket",  f"{idx}_perf_by_theta_gamma_ratio.csv")
    _export_group(df,    "exit_reason",         f"{idx}_perf_by_exit_reason.csv")
    # Monthly P&L
    df["entry_month"] = pd.to_datetime(df["entry_date"]).dt.to_period("M")
    monthly = df.groupby("entry_month").agg(
        trades=("pnl_net", "count"),
        total_pnl=("pnl_net", "sum"),
        mean_pnl=("pnl_net", "mean"),
        win_rate=("pnl_net", lambda x: (x > 0).mean() * 100),
    ).round(2)
    monthly.to_csv(csv_dir / f"{idx}_perf_by_month.csv")
    print(f"   Saved: {idx}_perf_by_month.csv")
    print(f"\n   All CSVs exported to: {csv_dir}")
    
    print(f"\nSummary written to {out_path}")
    return df


if __name__ == "__main__":
    run_exploratory()
