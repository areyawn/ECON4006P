"""
F7: Equity Performance Metrics
Reads existing trades + daily returns from D_backtest_engine output.
Computes: CAGR, total return, daily vol, Sharpe, Sortino, Calmar, max DD,
          monthly return table, annual return table.
"""
import sys, os
if len(sys.argv) > 1:
    os.environ["UNDERLYING"] = sys.argv[1]

import pandas as pd
import numpy as np
from pathlib import Path
from _config import (
    trades_short_parquet, daily_returns_short_parquet,
    manual_dir, UNDERLYING, PARAMS
)

if len(sys.argv) > 2:
    TRADES_FILE = Path(sys.argv[2])
else:
    TRADES_FILE = trades_short_parquet()

DAILY_FILE = daily_returns_short_parquet()
from _config import RISK_FREE_RATE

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
    if not TRADES_FILE.exists():
        print(f"Trades not found: {TRADES_FILE}. Run D first.")
        return
    trades = pd.read_parquet(TRADES_FILE)
    trades = _apply_date_cutoff(trades)
    
    starting_cap = PARAMS.get("starting_capital", 50_000_000)

    # Daily returns
    if DAILY_FILE.exists():
        daily = pd.read_parquet(DAILY_FILE)
    else:
        # Fallback: aggregate from trades
        trades["entry_date_norm"] = pd.to_datetime(trades["entry_date"]).dt.normalize()
        daily = trades.groupby("entry_date_norm").agg(pnl=("pnl_net", "sum")).reset_index()
        daily.rename(columns={"entry_date_norm": "date"}, inplace=True)

    daily["date"] = pd.to_datetime(daily["date"])
    # Exclude warmup period (2020) — no trades execute before LIVE_TRADING_START
    from _config import LIVE_TRADING_START, get_backtest_end_date
    daily = daily[daily["date"] >= pd.Timestamp(LIVE_TRADING_START)]
    
    # Apply end cutoff
    end = get_backtest_end_date()
    if end is not None:
        daily = daily[daily["date"].dt.date <= end]

    daily = daily.sort_values("date").reset_index(drop=True)

    if PARAMS.get("compounding_enabled", True) and "account_value" in daily.columns:
        prev_eq = daily["account_value"].shift(1).fillna(starting_cap)
        daily_ret = daily["pnl"] / prev_eq
        eq_curve = daily["account_value"]
    else:
        daily_ret = daily["pnl"] / starting_cap
        eq_curve = starting_cap + daily["pnl"].cumsum()

    # Core metrics
    n_days = len(daily)
    years = (daily["date"].max() - daily["date"].min()).days / 365.25
    final_eq = float(eq_curve.iloc[-1]) if len(eq_curve) > 0 else starting_cap
    total_return = (final_eq / starting_cap - 1) * 100
    cagr = ((final_eq / starting_cap) ** (1 / max(years, 0.01)) - 1) * 100

    # Risk metrics
    excess_ret = daily_ret  # institutional: strategy return IS excess return
    mean_r = excess_ret.mean()
    std_r = excess_ret.std()
    sharpe = mean_r / std_r * np.sqrt(252) if std_r > 0 else 0
    downside_std = np.sqrt(np.mean(np.minimum(excess_ret, 0)**2))
    sortino = mean_r / downside_std * np.sqrt(252) if downside_std > 0 else 0

    peak = eq_curve.cummax()
    dd_pct = (eq_curve - peak) / peak
    max_dd_pct = abs(dd_pct.min())
    calmar = (mean_r * 252) / max_dd_pct if max_dd_pct > 0 else 0

    # Trade-level
    n_trades = len(trades)
    wins = (trades["pnl_net"] > 0).sum()
    win_rate = wins / n_trades * 100 if n_trades > 0 else 0
    avg_win = trades.loc[trades["pnl_net"] > 0, "pnl_net"].mean() if wins > 0 else 0
    avg_loss = trades.loc[trades["pnl_net"] <= 0, "pnl_net"].mean() if n_trades - wins > 0 else 0
    pf = abs(trades.loc[trades["pnl_net"] > 0, "pnl_net"].sum() /
             trades.loc[trades["pnl_net"] < 0, "pnl_net"].sum()) if trades.loc[trades["pnl_net"] < 0, "pnl_net"].sum() != 0 else np.inf

    # Print
    print(f"\n{'='*60}")
    print(f"EQUITY PERFORMANCE METRICS — {UNDERLYING}")
    print(f"{'='*60}")
    print(f"Period:          {daily['date'].min().date()} → {daily['date'].max().date()} ({years:.1f}y)")
    print(f"Starting Capital:₹{starting_cap:,.0f}")
    print(f"Final Equity:    ₹{final_eq:,.0f}")
    print(f"Total Return:    {total_return:.2f}%")
    print(f"CAGR:            {cagr:.2f}%")
    print(f"Sharpe:          {sharpe:.3f}")
    print(f"Sortino:         {sortino:.3f}")
    print(f"Calmar:          {calmar:.3f}")
    print(f"Max Drawdown:    {max_dd_pct*100:.2f}%")
    print(f"Total Trades:    {n_trades:,}")
    print(f"Win Rate:        {win_rate:.1f}%")
    print(f"Profit Factor:   {pf:.2f}")
    print(f"Avg Win:         ₹{avg_win:,.0f}")
    print(f"Avg Loss:        ₹{avg_loss:,.0f}")

    # Monthly table
    daily["month"] = daily["date"].dt.to_period("M")
    monthly = daily.groupby("month")["pnl"].sum().reset_index()
    monthly["return_pct"] = monthly["pnl"] / starting_cap * 100
    print(f"\nMonthly Returns:")
    print(monthly.to_string(index=False))

    # Save
    manual_dir().mkdir(parents=True, exist_ok=True)
    out = manual_dir() / f"{UNDERLYING}_equity_metrics.txt"
    with open(out, "w") as f:
        f.write(f"Sharpe: {sharpe:.4f}\nSortino: {sortino:.4f}\nCalmar: {calmar:.4f}\n")
        f.write(f"CAGR: {cagr:.2f}%\nMax DD: {max_dd_pct*100:.2f}%\n")
        f.write(f"Total PnL: {final_eq - starting_cap:,.0f}\nTrades: {n_trades}\nWR: {win_rate:.1f}%\n")
    monthly.to_csv(manual_dir() / f"{UNDERLYING}_monthly_returns.csv", index=False)
    print(f"\nSaved: {out}")

if __name__ == "__main__":
    main()
