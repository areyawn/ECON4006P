import sys
import os

# ─── Layer-Awareness Override ───
if len(sys.argv) > 1:
    os.environ["UNDERLYING"] = sys.argv[1]

import numpy as np
import pandas as pd
from pathlib import Path

from _config import trades_short_parquet, manual_dir, UNDERLYING

# Allow sys.argv[2] to override the trades file
if len(sys.argv) > 2:
    TRADES_FILE = Path(sys.argv[2])
else:
    from _config import trades_short_parquet
    TRADES_FILE = trades_short_parquet()


# ─────────────────────────────────────────────────────────────────────────────
# Core Risk Functions
# ─────────────────────────────────────────────────────────────────────────────

def compute_var(returns: np.ndarray, confidence: float = 0.95) -> float:
    """Value at Risk (VaR) — loss not exceeded with probability `confidence`."""
    return float(np.nanpercentile(returns, (1 - confidence) * 100))


def compute_cvar(returns: np.ndarray, confidence: float = 0.95) -> float:
    """Conditional Value at Risk (CVaR / Expected Shortfall):
    mean of returns below the VaR threshold."""
    var = compute_var(returns, confidence)
    tail = returns[returns <= var]
    return float(np.nanmean(tail)) if len(tail) > 0 else var


def compute_tail_stats(pnl_series: np.ndarray) -> dict:
    """Comprehensive tail statistics for a P&L series."""
    from scipy import stats as scipy_stats
    pnl = np.asarray(pnl_series, dtype=float)
    pnl = pnl[np.isfinite(pnl)]
    if len(pnl) == 0:
        return {}

    var_95  = compute_var(pnl, 0.95)
    var_99  = compute_var(pnl, 0.99)
    cvar_95 = compute_cvar(pnl, 0.95)
    cvar_99 = compute_cvar(pnl, 0.99)

    result = {
        "n_observations":  len(pnl),
        "mean":            float(np.mean(pnl)),
        "std":             float(np.std(pnl)),
        "skewness":        float(scipy_stats.skew(pnl)),
        "excess_kurtosis": float(scipy_stats.kurtosis(pnl)),
        "VaR_95":          var_95,
        "VaR_99":          var_99,
        "CVaR_95":         cvar_95,
        "CVaR_99":         cvar_99,
        "ES_95":           cvar_95,  # alias
        "ES_99":           cvar_99,  # alias
    }

    # Parametric t-distribution VaR
    try:
        from scipy.stats import t as t_dist
        nu_fit, loc_fit, scale_fit = t_dist.fit(pnl)
        
        if nu_fit < 2.0:
            # Degenerate fit: df < 2 means no finite variance. Use empirical quantiles only.
            result["VaR_95_parametric_t"] = np.nan
            result["VaR_99_parametric_t"] = np.nan
            result["t_dist_nu"] = float(nu_fit)
            result["t_dist_note"] = "df < 2: parametric VaR undefined (infinite variance)"
        else:
            var_95_param = t_dist.ppf(0.05, nu_fit, loc=loc_fit, scale=scale_fit)
            var_99_param = t_dist.ppf(0.01, nu_fit, loc=loc_fit, scale=scale_fit)
            result["VaR_95_parametric_t"] = float(var_95_param)
            result["VaR_99_parametric_t"] = float(var_99_param)
            result["t_dist_nu"] = float(nu_fit)
    except Exception:
        pass

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Capital Efficiency
# ─────────────────────────────────────────────────────────────────────────────

def compute_capital_efficiency(total_pnl: float, span_margin: float,
                                expected_shortfall: float) -> dict:
    """
    Institutional capital efficiency metrics:
      - Return / SPAN margin: how much P&L per unit of margin required
      - Return / Expected Shortfall (CFAR): risk-adjusted return on capital-at-risk
    """
    return {
        "total_pnl":              total_pnl,
        "span_margin_used":       span_margin,
        "return_per_span":        total_pnl / span_margin if span_margin > 0 else np.nan,
        "return_per_ES_95":       total_pnl / abs(expected_shortfall) if expected_shortfall != 0 else np.nan,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Summary Formatter
# ─────────────────────────────────────────────────────────────────────────────

def format_diagnostics(
    trade_stats: dict,
    daily_stats: dict,
    cap_eff: dict,
    underlying: str,
) -> str:
    """Return formatted text report."""
    lines = []
    lines.append("=" * 70)
    lines.append(f"TAIL RISK & CAPITAL EFFICIENCY DIAGNOSTICS — {underlying}")
    lines.append("=" * 70)

    lines.append("\n── TRADE-LEVEL P&L DISTRIBUTION ──────────────────────────────────")
    for k, v in trade_stats.items():
        lines.append(f"  {k:<25s}: {v:>14,.4f}" if isinstance(v, float) else f"  {k:<25s}: {v}")

    lines.append("\n── DAILY P&L DISTRIBUTION ─────────────────────────────────────────")
    for k, v in daily_stats.items():
        lines.append(f"  {k:<25s}: {v:>14,.4f}" if isinstance(v, float) else f"  {k:<25s}: {v}")

    if cap_eff:
        lines.append("\n── CAPITAL EFFICIENCY ──────────────────────────────────────────────")
        for k, v in cap_eff.items():
            lines.append(f"  {k:<30s}: {v:>14,.4f}" if isinstance(v, (int, float)) and v == v else f"  {k:<30s}: {v}")

    lines.append("\n" + "=" * 70)
    return "\n".join(lines)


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
        # Avoid double-parsing if already datetime
        if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
            df[date_col] = pd.to_datetime(df[date_col])
        return df[df[date_col].dt.date <= end]
    return df


def main():
    """Compute tail diagnostics for configured underlying."""
    from _config import (trades_short_parquet, daily_returns_short_parquet,
                        manual_dir, UNDERLYING, MARGIN_CONFIG, get_backtest_end_date)

    tp = trades_short_parquet()
    dp = daily_returns_short_parquet()

    if not tp.exists():
        print(f"Trades file not found: {tp}. Run D_backtest_engine.py first.")
        return

    trades_df = pd.read_parquet(tp)
    trades_df = _apply_date_cutoff(trades_df)
    trade_pnl = trades_df["pnl_net"].dropna().values

    daily_pnl = None
    if dp.exists():
        daily_df = pd.read_parquet(dp)
        # Exclude warmup period (2020)
        from _config import LIVE_TRADING_START
        if "date" in daily_df.columns:
            daily_df["date"] = pd.to_datetime(daily_df["date"])
            daily_df = daily_df[daily_df["date"] >= pd.Timestamp(LIVE_TRADING_START)]
            # Truncate at cutoff
            end = get_backtest_end_date()
            if end is not None:
                daily_df = daily_df[daily_df["date"].dt.date <= end]
        if "pnl" in daily_df.columns:
            daily_pnl = daily_df["pnl"].dropna().values
        elif "daily_pnl" in daily_df.columns:
            daily_pnl = daily_df["daily_pnl"].dropna().values
        elif "pnl_net" in daily_df.columns:
            daily_pnl = daily_df["pnl_net"].dropna().values

    trade_stats = compute_tail_stats(trade_pnl)
    daily_stats = compute_tail_stats(daily_pnl) if daily_pnl is not None else {}

    # Capital efficiency: use SPAN margin from config, daily ES_95 as risk capital
    margin_cfg = MARGIN_CONFIG.get(UNDERLYING, {})
    span_per_lot = margin_cfg.get("span", 0)
    total_pnl = float(np.sum(trade_pnl))
    es_95_daily = daily_stats.get("CVaR_95", np.nan)
    cap_eff = compute_capital_efficiency(total_pnl, span_per_lot, es_95_daily)

    report = format_diagnostics(trade_stats, daily_stats, cap_eff, UNDERLYING)
    print(report)

    manual_dir().mkdir(parents=True, exist_ok=True)
    out_path = manual_dir() / f"{UNDERLYING}_tail_diagnostics.txt"
    with open(out_path, "w") as f:
        f.write(report)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
