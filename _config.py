"""
Central config for Diss_Research pipeline.
All scripts (A1–G3) read UNDERLYING and paths from here.
Switch to BANKNIFTY or FINNIFTY by changing UNDERLYING only.
"""
from pathlib import Path

# Base project directory
BASE = Path("/Users/aryan/Desktop/Diss_Research")

import os
# Underlying: NIFTY | BANKNIFTY | FINNIFTY
UNDERLYING = os.environ.get("UNDERLYING", "NIFTY")

# ── Market Parameters (single source of truth) ──────────────────────────
RISK_FREE_RATE   = 0.06679   # India 10Y benchmark (RBI, as of 2025)
DIVIDEND_YIELD   = 0.015     # NIFTY/BANKNIFTY trailing 12m div yield
N_HMM_STATES     = 3         # 3-state HMM: Low / Mid / High volatility regime

# ── Trading Period ───────────────────────────────────────────────────────
# First date on which the strategy can execute trades.
# 2020 is used exclusively as warmup for HMM (C2), HAR-RV (B3), GARCH (B2).
# HMM requires min_fit_obs=252 trading days; Jan 2021 is the first date with
# valid regime labels. All scripts from D onwards skip dates before this.
LIVE_TRADING_START = "2021-01-01"

# ── Backtest End Dates ───────────────────────────────────────────────────────
# NIFTY retained its weekly Tuesday expiry post-SEBI (Nov 2024) → no cutoff.
# BANKNIFTY and FINNIFTY weekly expiries were discontinued on Nov 20 2024.
# Post-break: only monthly expiry available → intraday DTE≤7 strategy inapplicable.
# Sample size post-break: BANKNIFTY=18 days, FINNIFTY=22 days — too sparse.
# All analysis for BANKNIFTY and FINNIFTY truncated at Nov 19 2024 (inclusive).
BACKTEST_END_DATE = {
    "NIFTY":     None,          # No cutoff — strategy viable through full sample
    "BANKNIFTY": "2024-11-19",  # Last day before SEBI weekly expiry discontinuation
    "FINNIFTY":  "2024-11-19",  # Same SEBI date
}

def get_backtest_end_date(underlying: str = None):
    """
    Returns a datetime.date end date for the backtest, or None if no cutoff applies.
    Usage: if d > get_backtest_end_date(): skip
    """
    import datetime as _dt
    u = underlying or UNDERLYING
    end_str = BACKTEST_END_DATE.get(u)
    if end_str is None:
        return None
    return _dt.date.fromisoformat(end_str)

# Lot size regime:
#   True  → historically accurate lot size per contract expiry (NSE change dates applied)
#   False → current static lot sizes for all trades (NIFTY=65, BANKNIFTY=30, FINNIFTY=60)
DYNAMIC_LOT_SIZES = True

# Updated Margin Parameters (NSE 2026 Estimates — lot_size reflects current Oct 2025+ values)
MARGIN_CONFIG = {
    "NIFTY":     {"span": 110000, "exposure_pct": 0.02, "lot_size": 65},  # Oct 2025 revision
    "BANKNIFTY": {"span": 185000, "exposure_pct": 0.02, "lot_size": 30},  # Oct 2025 revision
    "FINNIFTY":  {"span":  95000, "exposure_pct": 0.02, "lot_size": 60},  # Oct 2025 revision
}

# Lot size per underlying — current (Oct 2025+) static values
LOT_SIZES = {k: v["lot_size"] for k, v in MARGIN_CONFIG.items()}

def get_verified_lot_size(symbol: str, expiry_date) -> int:
    """
    Returns the exact historical lot size for a contract based on its expiry date.
    Source: NSE circulars, validated against lot_sizes_revision.md (Feb 2026).
    """
    import pandas as pd
    exp = pd.Timestamp(expiry_date)

    if symbol == "NIFTY":
        if exp >= pd.Timestamp("2025-10-28"): return 65   # Oct 2025 revision
        if exp >= pd.Timestamp("2024-11-20"): return 75   # SEBI INR 15L floor mandate
        if exp >= pd.Timestamp("2024-04-26"): return 25   # Apr 2024 halving for retail
        if exp >= pd.Timestamp("2021-07-01"): return 50   # Standard review
        return 75                                          # Pre-2021

    if symbol == "BANKNIFTY":
        if exp >= pd.Timestamp("2025-10-28"): return 30   # Oct 2025 revision
        if exp >= pd.Timestamp("2025-04-25"): return 35   # Apr 2025 revision
        if exp >= pd.Timestamp("2024-11-20"): return 30   # SEBI INR 15L floor mandate
        if exp >= pd.Timestamp("2023-07-01"): return 15   # Standard review
        if exp >= pd.Timestamp("2021-07-01"): return 25   # Standard review
        return 20                                          # Pre-2021

    if symbol == "FINNIFTY":
        if exp >= pd.Timestamp("2025-10-28"): return 60   # Oct 2025 revision
        if exp >= pd.Timestamp("2024-11-20"): return 65   # SEBI INR 15L floor mandate
        if exp >= pd.Timestamp("2024-08-06"): return 25   # Aug 2024 revision
        if exp >= pd.Timestamp("2021-07-01"): return 40   # Standard review
        return 65                                          # Launch size

    # Fallback: return current static lot size
    return LOT_SIZES.get(symbol, 65)

def get_lot_size(underlying: str = None, expiry_date=None) -> int:
    """
    Returns the lot size for the given underlying.
    Respects DYNAMIC_LOT_SIZES: if True and expiry_date given, returns historically
    accurate lot size; if False, always returns the current static lot size.
    """
    sym = underlying or UNDERLYING
    if DYNAMIC_LOT_SIZES and expiry_date is not None:
        return get_verified_lot_size(sym, expiry_date)
    return LOT_SIZES.get(sym, 65)

def calculate_required_margin(underlying, spot_price, num_lots, expiry_date=None):
    config = MARGIN_CONFIG[underlying]
    if DYNAMIC_LOT_SIZES and expiry_date is not None:
        lot_size = get_verified_lot_size(underlying, expiry_date)
    else:
        lot_size = config["lot_size"]
    exposure_margin = spot_price * lot_size * config["exposure_pct"]
    total_margin_per_lot = config["span"] + exposure_margin
    return total_margin_per_lot * num_lots

# Path templates (all use UNDERLYING)
def raw_options_dir(underlying: str = None):
    u = underlying or UNDERLYING
    return BASE / "0_raw_data" / u / "01_options_data"

def raw_spot_dir(underlying: str = None):
    u = underlying or UNDERLYING
    return BASE / "0_raw_data" / u / "02_spot_data"

def research_dir(underlying: str = None):
    return BASE / "1_intermediate" / "01_research_tables"

def straddle_dir(underlying: str = None):
    return BASE / "1_intermediate" / "02_straddles"

def backtest_dir(underlying: str = None):
    return BASE / "1_intermediate" / "03_backtests"

def manual_dir(underlying: str = None):
    return BASE / "4_manual_checks"

def panel_parquet(underlying: str = None):
    u = underlying or UNDERLYING
    return research_dir() / f"{u}_intraday_panel.parquet"

def panel_csv(underlying: str = None):
    u = underlying or UNDERLYING
    return manual_dir() / f"{u}_intraday_panel.csv"

def research_parquet(underlying: str = None):
    u = underlying or UNDERLYING
    return research_dir() / f"{u}_intraday_research.parquet"

def research_csv(underlying: str = None):
    u = underlying or UNDERLYING
    return manual_dir() / f"{u}_intraday_research.csv"



def pairs_no_convergence_parquet(underlying: str = None):
    u = underlying or UNDERLYING
    return straddle_dir() / f"{u}_intraday_pairs_no_convergence.parquet"


def volatility_table_parquet(underlying: str = None):
    u = underlying or UNDERLYING
    return research_dir() / f"{u}_intraday_volatility.parquet"

def volatility_table_csv(underlying: str = None):
    u = underlying or UNDERLYING
    return manual_dir() / f"{u}_intraday_volatility.csv"

def garch_cond_vol_parquet(underlying: str = None):
    u = underlying or UNDERLYING
    return research_dir() / f"{u}_intraday_garch_cond_vol.parquet"

def garch_cond_vol_csv(underlying: str = None):
    u = underlying or UNDERLYING
    return manual_dir() / f"{u}_intraday_garch_cond_vol.csv"

def trades_short_parquet(underlying: str = None):
    u = underlying or UNDERLYING
    return backtest_dir() / f"{u}_trades_short.parquet"

def daily_returns_short_parquet(underlying: str = None):
    u = underlying or UNDERLYING
    return backtest_dir() / f"{u}_daily_returns_short.parquet"

def variance_swap_parquet(underlying: str = None):
    u = underlying or UNDERLYING
    return research_dir() / f"{u}_variance_swap_strikes.parquet"

def har_rv_parquet(underlying: str = None):
    u = underlying or UNDERLYING
    return research_dir() / f"{u}_har_rv_forecast.parquet"

def hmm_regime_parquet(underlying: str = None):
    u = underlying or UNDERLYING
    return research_dir() / f"{u}_hmm_regimes.parquet"

def vrp_decomposition_parquet(underlying: str = None):
    u = underlying or UNDERLYING
    return research_dir() / f"{u}_vrp_decomposition.parquet"

def svi_deviation_parquet(underlying: str = None):
    u = underlying or UNDERLYING
    return research_dir() / f"{u}_svi_deviation.parquet"

def volatility_skew_parquet(underlying: str = None):
    u = underlying or UNDERLYING
    return research_dir() / f"{u}_volatility_skew.parquet"

def iv_term_structure_parquet(underlying: str = None):
    u = underlying or UNDERLYING
    return research_dir() / f"{u}_iv_term_structure.parquet"

def dealer_gamma_parquet(underlying: str = None):
    u = underlying or UNDERLYING
    return research_dir() / f"{u}_dealer_gamma.parquet"

# ========================= STRATEGY PARAMS =========================
# Single source of truth for all strategy parameters.
# All scripts from D onwards import PARAMS from here.
# To change any parameter for all tests, edit here only.
PARAMS = {
    # ── Entry / Exit timing ───────────────────────────────────────
    "entry_start_time":       "10:00:00",  # earliest bar to enter
    "entry_end_time":         "14:00:00",  # latest bar to enter
    
    # ── Multi-Strategy Flags ──────────────────────────────────────
    "pair_type_filter":         None,    # Restrict candidates to "straddle" or "strangle" only.
                                         # None = no restriction. Applied in prefilter_day_candidates().
    "regime_conditional":       False,   # Layer 3 flag. When True, apply_vol_filters() selects
                                         # pair type from HMM regime. Requires hmm_df loaded.
    "regime_straddle":          0,       # HMM regime value → trade ATM straddles
    "regime_strangle":          1,       # HMM regime value → trade OTM strangles
    "regime_flat":              2,       # HMM regime value → no trade (stand aside)
    "soft_exit_time":         "15:00:00",  # begin unwinding
    "hard_exit_time":         "15:29:00",  # force-exit all
    # ── Trade selection ───────────────────────────────────────────
    "dte_max":                7,           # max days-to-expiry at entry (DTE=3 lost -INR 1.59M)
    "moneyness_max_pts":      150,         # max |spot - strike| in points
    "delta_max":              0.1,         # max abs delta at entry
    "min_premium_per_leg":    15,          # min INR  premium per leg
    "min_volume_per_leg":     200,          # §1.1: Gate ghost-liquidity strikes (was 0)
    "min_oi_per_leg":         1000,         # §1.1: Filter strikes with no market-making interest (was 0)
    # ── Vol filters (default to None so engine lets them pass) ────
    "iv_percentile_min":      0.0,         # min rolling IV percentile (low IV = better PF per forensics)
    "iv_percentile_max":      1.0,        # §2.1 Finding A: high IV pct → lower PF/win rate. Cap at 72nd pct.
    "iv_percentile_window_days": 20,       # lookback window for IV pct
    #"theta_gamma_min":        None,     # min theta/gamma pair score (legacy metric)
    #"theta_pair_max":         None,        # Disabled (native structure check is too restrictive)
    #"gamma_pair_min":         None,        # Disabled (native structure check is too restrictive)
    #"gamma_percentile_min":   None,        # min gamma percentile
    #"rv_early_percentile_min": None,       # min early-session RV %ile
    #"rv_tercile_min":         None,        # min RV tercile bucket (0/1/2)
    #"rv_tercile_max":         None,  # §1.7: FINNIFTY Tercile 2 = PF 0.584
    # ── Structural feature filters (None = disabled) ──────────────
    #"0dte_min_entry_time":    None,        # skip 0-DTE trades before this time (e.g. "12:00:00")
    "iv_rv_ratio_threshold":  1.2,         # IV/RV gate: trade only when candidate_iv > threshold * sqrt(rv_today)
    #"overnight_gap_max_pct":  None,        # skip day if overnight gap exceeds threshold (e.g. 0.005)
    # ── Bid-Ask / Liquidity Proxy ─────────────────────────────────
    #"max_bid_ask_spread_proxy_pct": None,  # §1.2: Reject if (high-low)/close > threshold. None = disabled.
    # ── RV Spike / Volatility Shock ───────────────────────────────
    #"rv_spike_ratio_max":     None,        # §1.3: Block day if rv_early/prior_rv > threshold. None = disabled.
    # ── Intraday Momentum / Range ─────────────────────────────────
    #"max_open_to_entry_move_pct": None,    # §1.4: Skip entry if |spot-open|/open > threshold. None = disabled.
    #"max_intraday_range_pct": None,        # §1.5: Skip entry if (high-low)/open > threshold. None = disabled.
    # ── Jump Day Block ────────────────────────────────────────────
    "avoid_jump_regimes":     True,        # §1.6: BANKNIFTY PF 0.843 on jump days
    # ── VRP / Forecasting Filters (all disabled by default) ──────
    "har_rv_filter_enabled":  True,        # Require IV² > HAR-RV 1-day forecast (variance overpriced)
    "garch_max_cond_vol":     None,        # Disabled — was cutting profitable trades alongside risky ones
    # hmm_max_regime: 3-state HMM for all underlyings (0=Low, 1=Mid, 2=High).
    # max=1 → trade Low+Mid, block High regime. max=0 → trade Low only.
    "hmm_max_regime":         1, # Block regime 2 (high vol / crash)
    "use_model_free_vrp":     False,       # §2.1 Finding B: Coverage too low for production
    "svi_deviation_min":      None,  # §2.1 Finding D: <-0.02 = 37.5% win, INR -10.8K avg
    "svi_deviation_max":      None,        # No upper ceiling supported by current forensic data
   # "vol_skew_min":           None,        # Disabled: Negative skew bucket is marginally profitable
    #"vol_skew_max":           None,        # Disabled as entry gate (data too sparse); use for regression/diagnostics
    # ── Future P3+ stubs (disabled until precomputation scripts built) ──
 ###   "min_iv_term_structure_slope": None,    # §1.8: Requires C5_iv_term_structure.py
 ###   "min_dealer_gamma_proxy": None,        # §1.9: Requires C6_dealer_gamma.py diagnostic first

 ###   "skip_macro_event_days":  False,       # §1.11: Requires macro_event_dates.py calendar
    # ── Profit / Loss ─────────────────────────────────────────────
    "profit_target_pct":      50.0,         # % of COLLECTED PREMIUM (PDP, not margin/capital). See RoM in results.
    "stop_loss_pct":          100.0,         # % of COLLECTED PREMIUM (PDP, not margin/capital). Asymmetric: 50/100 = 0.5x reward/risk.
    "daily_loss_limit_pct":   2.0,         # max daily portfolio loss %
    # ── Capital / Sizing ──────────────────────────────────────────
    "starting_capital":       50_000_000,  # INR 5Cr institutional base
    "margin_buffer_pct":      1.20,        # keep 20% cash buffer for MTM
    "compounding_enabled":    True,        # grow equity geometrically
    "max_trade_allocation_pct": 0.15,      # max 15% of equity per trade
    "max_concurrent_positions": 60,
    # ── Transaction costs ─────────────────────────────────────────
    "entry_cost_pct":         0.047,       # institutional brokerage tier
    "exit_cost_pct":          0.147,       # institutional brokerage tier
    #"bid_ask_spread_pct":     0.005,   # half-spread fill cost on each leg entry/exit
    # ── Debug ─────────────────────────────────────────────────────
    "verbose":                False,
}
