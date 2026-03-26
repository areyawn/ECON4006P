"""
SCRIPT D: VRP SHORT STRADDLE BACKTEST ENGINE

Delta-neutral ATM short straddle designed to harvest the Volatility Risk Premium (VRP).
Reads candidate pairs from A5 (pairs_no_convergence_parquet).

Entry:  10:00–14:00, DTE ≤ 7, moneyness ≤ 150pt, |delta_pair| ≤ 0.1, min premium ₹15/leg.
Gates:  IV/RV ratio > 1.2, HAR-RV overpricing (IV² > forecast), HMM regime ≤ max,
        jump-day cooldown, IV percentile band, optional SVI/skew/K_var gates.
Exit:   +50% PDP profit target, −100% PDP stop loss, 15:00 soft exit, 15:29 hard exit.
MTM:    P&L = (premium collected) − (buyback cost) − (transaction costs).
Exec:   1-bar delay (signal on bar t, fill at open of bar t+1), bid-adjusted fill.
Sizing: Compounding equity, max 15% per trade, 20% margin buffer, dynamic lot sizes.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, time as dt_time
import warnings
import scipy.stats as stats
warnings.filterwarnings("ignore")

from _config import (
    get_lot_size,
    get_verified_lot_size,
    calculate_required_margin,
    UNDERLYING,
    PARAMS,
    pairs_no_convergence_parquet,
    research_parquet,
    backtest_dir,
    manual_dir,
    trades_short_parquet,
    daily_returns_short_parquet,
    volatility_table_parquet,
    garch_cond_vol_parquet,
    har_rv_parquet,
    hmm_regime_parquet,
    variance_swap_parquet,
    svi_deviation_parquet,
    volatility_skew_parquet,
    iv_term_structure_parquet,
    dealer_gamma_parquet,
)

INPUT_FILE = pairs_no_convergence_parquet()
RESEARCH_FILE = research_parquet()
OUTPUT_DIR = backtest_dir()
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
# LOT_SIZE is now dynamic per expiry — see Position.__init__

_WARNED_MISSING_PRICE = False

# PARAMS imported from config.py — edit there to apply changes across all scripts.


def load_data(filepath):
    df = pd.read_parquet(filepath)
    # Normalize column names to accept pairs parquet from A5 or alternates (e.g. close_call/close_put)
    renames = {}
    if "price_call" not in df.columns and "close_call" in df.columns:
        renames["close_call"] = "price_call"
    if "price_put" not in df.columns and "close_put" in df.columns:
        renames["close_put"] = "price_put"
    if renames:
        df = df.rename(columns=renames)
    if not pd.api.types.is_datetime64_any_dtype(df["datetime"]):
        df["datetime"] = pd.to_datetime(df["datetime"])
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"])
    if "expiry_date" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["expiry_date"]):
        df["expiry_date"] = pd.to_datetime(df["expiry_date"])
    # Use trading-day DTE if available from A4; fall back to calendar-day DTE.
    # A4 writes dte_trading to the research parquet. A5 carries it through
    # to the pairs parquet via the leg merge.
    # This matters for Monday entries on Thursday-expiry weekly contracts:
    # calendar DTE=3 would incorrectly block them; trading DTE=2 is correct.
    if "dte_trading_call" in df.columns:
        df["DTE"] = df["dte_trading_call"].fillna(
            (df["expiry_date"] - df["date"]).dt.days
        )
    elif "dte_trading" in df.columns:
        df["DTE"] = df["dte_trading"].fillna(
            (df["expiry_date"] - df["date"]).dt.days
        )
    else:
        df["DTE"] = (df["expiry_date"] - df["date"]).dt.days
    critical = ["price_call", "price_put", "delta_call", "delta_put", "delta_pair"]
    missing = [c for c in critical if c not in df.columns]
    if missing:
        raise ValueError(
            f"Pairs parquet missing required columns: {missing}. "
            f"Expected output from A5_build_vrp_pairs.py (columns: price_call, price_put, delta_call, delta_put, delta_pair). "
            f"Present columns: {list(df.columns)}"
        )
    df = df.dropna(subset=critical).drop_duplicates()
    df["time_obj"] = df["datetime"].dt.time
    df = df.sort_values(["date", "datetime"]).reset_index(drop=True)
    # Precompute global gamma quantiles so gamma_percentile filter can use dataset-level cutoffs
    if "gamma_pair" in df.columns:
        gamma_vals = df["gamma_pair"].dropna()
        df.attrs["gamma_q25"] = float(gamma_vals.quantile(0.25))
        df.attrs["gamma_q50"] = float(gamma_vals.quantile(0.50))
        df.attrs["gamma_q75"] = float(gamma_vals.quantile(0.75))
    
    # Truncate BANKNIFTY/FINNIFTY pairs data at SEBI structural break
    from _config import get_backtest_end_date as _get_end
    _end = _get_end()
    if _end is not None:
        df = df[df["date"].dt.date <= _end]
    return df


def load_research_data(filepath):
    df = pd.read_parquet(filepath)
    for c in ["datetime", "date", "expiry_date"]:
        if c in df.columns and not pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = pd.to_datetime(df[c])
    for c in ["datetime", "date", "expiry_date", "right", "strike_price", "close"]:
        if c not in df.columns:
            raise ValueError(f"Research missing: {c}")
    df = df.dropna(subset=["close", "strike_price", "right"])
    df = df.sort_values(["date", "datetime"]).reset_index(drop=True)
    return df


def compute_iv_percentile_lookup(research_df, window_days=20):
    """Compute daily ATM IV percentile using cross-sectional IV across all expiries.

    Old approach ranked IV per-expiry, but NSE weekly options only trade 1-5 days
    making per-expiry windows too sparse (most had 0-2 observations).

    New approach: compute a single daily ATM IV level (median IV of ATM strikes
    across all expiries), then rank each day against the trailing `window_days`
    window (ending at T-1 to avoid look-ahead bias).

    Returns a DataFrame with columns [date, daily_atm_iv, iv_percentile].
    """
    if "iv" not in research_df.columns:
        return pd.DataFrame(columns=["date", "daily_atm_iv", "iv_percentile"])
    rdf = research_df.dropna(subset=["iv"]).copy()
    if len(rdf) == 0:
        return pd.DataFrame(columns=["date", "daily_atm_iv", "iv_percentile"])

    rdf["date_only"] = rdf["date"].dt.date

    # Use median IV per day across all strikes/expiries (robust to outliers)
    daily_iv = rdf.groupby("date_only")["iv"].median().reset_index()
    daily_iv.columns = ["date_only", "daily_atm_iv"]
    daily_iv = daily_iv.sort_values("date_only").reset_index(drop=True)

    # Compute rolling percentile rank (T-1 window to avoid look-ahead)
    percentiles = []
    iv_vals = daily_iv["daily_atm_iv"].values
    for i in range(len(daily_iv)):
        # Window: [i - window_days, i) — excludes current day
        start = max(0, i - window_days)
        window = iv_vals[start:i]
        if len(window) >= 2:
            pct = float(np.sum(window <= iv_vals[i]) / len(window))
        else:
            pct = 0.5  # insufficient data
        percentiles.append(pct)

    daily_iv["iv_percentile"] = percentiles
    daily_iv = daily_iv.rename(columns={"date_only": "date"})
    return daily_iv


def get_iv_percentile_for_candidate(iv_pct_dict, current_date, candidate):
    """Look up the daily IV percentile for a given trading date."""
    if not iv_pct_dict:
        return 0.5
    cd = current_date if not hasattr(current_date, "date") else current_date.date()
    return iv_pct_dict.get(cd, 0.5)


def load_all_shared_data(params=None):
    """
    Consolidated loader for all backtest dependencies.
    Useful for parallel sweeps where data should be loaded once in the main process.
    """
    p = params if params is not None else PARAMS
    
    # 1. Option Pairs & Research
    df = load_data(INPUT_FILE)
    research_df = load_research_data(RESEARCH_FILE)
    
    # 2. Daily cross-sectional IV percentiles
    iv_lookup = compute_iv_percentile_lookup(
        research_df, window_days=p.get("iv_percentile_window_days", 20)
    )
    
    # 3. Intermediate filter tables
    vol_df = None
    vol_path = volatility_table_parquet()
    if vol_path.exists():
        vol_df = pd.read_parquet(vol_path)
        vol_df["date"] = pd.to_datetime(vol_df["date"])

    garch_df = None
    garch_path = garch_cond_vol_parquet()
    if garch_path.exists() and (p.get("garch_max_cond_vol") is not None):
        garch_df = pd.read_parquet(garch_path)
        garch_df["date"] = pd.to_datetime(garch_df["date"])

    har_df = None
    har_path = har_rv_parquet()
    if har_path.exists() and p.get("har_rv_filter_enabled", False):
        har_df = pd.read_parquet(har_path)
        har_df["date"] = pd.to_datetime(har_df["date"])

    hmm_df = None
    hmm_path = hmm_regime_parquet()
    if hmm_path.exists():
        hmm_df = pd.read_parquet(hmm_path)
        hmm_df["date"] = pd.to_datetime(hmm_df["date"])

    var_swap_df = None
    vs_path = variance_swap_parquet()
    if vs_path.exists():
        var_swap_df = pd.read_parquet(vs_path)
        var_swap_df["date"]        = pd.to_datetime(var_swap_df["date"])
        var_swap_df["expiry_date"] = pd.to_datetime(var_swap_df["expiry_date"])

    svi_df = None
    svi_path = svi_deviation_parquet()
    if svi_path.exists():
        svi_df = pd.read_parquet(svi_path)
        svi_df["date"] = pd.to_datetime(svi_df["date"])
            
    vol_skew_df = None
    skew_path = volatility_skew_parquet()
    if skew_path.exists():
        vol_skew_df = pd.read_parquet(skew_path)
        vol_skew_df["date"] = pd.to_datetime(vol_skew_df["date"])

    return {
        "df": df,
        "research_df": research_df,
        "iv_lookup": iv_lookup,
        "vol_df": vol_df,
        "garch_df": garch_df,
        "har_df": har_df,
        "hmm_df": hmm_df,
        "var_swap_df": var_swap_df,
        "svi_df": svi_df,
        "vol_skew_df": vol_skew_df
    }


def filter_candidates_by_iv(candidates, current_date, iv_pct_dict, min_percentile, max_percentile=1.0):
    """Filter candidates based on the daily IV percentile (cross-sectional)."""
    if not candidates:
        return candidates
    if not iv_pct_dict:
        return candidates
    pct = get_iv_percentile_for_candidate(iv_pct_dict, current_date, None)
    if min_percentile <= pct <= max_percentile:
        return candidates  # All candidates pass — it's a day-level filter
    return []  # Entire day is filtered out


def select_best_candidate(candidates):
    if not candidates:
        return None
    return min(candidates, key=lambda x: abs(x["moneyness_call_pts"]))


def build_research_index(day_research_df):
    """Pre-index a day's research data for O(1) lookups.
    Returns dict: (strike, right, expiry_date_norm) -> list of (datetime, close) sorted by datetime.
    Uses vectorized pandas operations for speed."""
    if len(day_research_df) == 0:
        return {}
    tmp = day_research_df[["strike_price", "right", "expiry_date", "datetime", "close"]].copy()
    tmp["exp_norm"] = pd.to_datetime(tmp["expiry_date"]).dt.normalize()
    tmp = tmp.sort_values("datetime")
    idx = {}
    for (strike, right, exp), grp in tmp.groupby(["strike_price", "right", "exp_norm"]):
        idx[(strike, right, exp)] = list(zip(grp["datetime"].values, grp["close"].values))
    return idx


def get_position_prices_from_research(day_research_idx, position, cutoff_datetime):
    """Fast O(1) lookup using pre-built index instead of DataFrame scans.
    Accepts ShortPosition object or a candidate dict."""
    if isinstance(position, dict):
        exp = pd.Timestamp(position.get("expiry_date")).normalize()
        c_strike = position.get("K_call")
        p_strike = position.get("K_put")
    else:
        exp = pd.Timestamp(position.entry_expiry).normalize()
        c_strike = position.call_strike
        p_strike = position.put_strike
        
    call_key = (c_strike, "Call", exp)
    if call_key not in day_research_idx:
        call_key = (c_strike, "CALL", exp)
        
    put_key = (p_strike, "Put", exp)
    if put_key not in day_research_idx:
        put_key = (p_strike, "PUT", exp)
    call_bars = day_research_idx.get(call_key)
    put_bars = day_research_idx.get(put_key)
    if not call_bars or not put_bars:
        return None, None, None
    # Find latest bar <= cutoff for each
    call_price, call_dt = None, None
    for dt, price in reversed(call_bars):
        if dt <= cutoff_datetime:
            call_price, call_dt = price, dt
            break
    put_price, put_dt = None, None
    for dt, price in reversed(put_bars):
        if dt <= cutoff_datetime:
            put_price, put_dt = price, dt
            break
    if call_price is None or put_price is None:
        return None, None, None
    bar_dt = min(call_dt, put_dt)  # Use the earlier of the two for safety
    return call_price, put_price, bar_dt


def cap_exit_for_recording(position, exit_dt, pnl_pct, pnl_net, pnl_gross, exit_cost, hard_exit_cutoff, params):
    exit_ts = pd.Timestamp(exit_dt)
    hard_ts = pd.Timestamp(hard_exit_cutoff)
    exit_dt_use = min(exit_ts, hard_ts)
    # DIAGNOSTIC: Remove the perfect SL cap to account for gap slippage (Issue D)
    pnl_pct_use, pnl_net_use, pnl_gross_use = pnl_pct, pnl_net, pnl_gross
    return exit_dt_use, pnl_pct_use, pnl_net_use, pnl_gross_use


# -----------------------------------------------------------------------------
# SHORT POSITION & MTM
# -----------------------------------------------------------------------------


class ShortPosition:
    """Single short straddle (sell call + put)."""

    def __init__(self, entry_bar, entry_datetime, num_lots, params):
        self.stage = 1
        self.direction = "short"
        self.status = "open"
        self.entry_datetime = entry_datetime
        self.entry_date = entry_datetime.date() if hasattr(entry_datetime, "date") else entry_datetime
        self.num_lots = num_lots
        self.params = params
        bar = entry_bar
        self.call_strike = bar["K_call"]
        self.put_strike = bar["K_put"]
        self.call_entry_price = bar["price_call"]
        self.put_entry_price = bar["price_put"]
        self.entry_expiry = pd.to_datetime(bar.get("expiry_date")) if bar.get("expiry_date") is not None else None
        self.entry_gamma_pair = bar.get("gamma_pair")
        self.entry_theta_pair = bar.get("theta_pair")
        self.entry_iv_percentile = None
        
        # Metadata fields (Phase D/E)
        self.hmm_regime_entry = None
        self.cond_vol_garch_entry = None
        self.rv_forecast_har_entry = None
        self.k_var_entry = None
        self.svi_deviation_entry = None
        
        self.call_units = num_lots * get_lot_size(UNDERLYING, self.entry_expiry or pd.Timestamp.now())
        self.put_units  = num_lots * get_lot_size(UNDERLYING, self.entry_expiry or pd.Timestamp.now())
        self.notional = (self.call_entry_price + self.put_entry_price) * self.call_units
        self.margin_used = 0.0  # Set by the engine
        self.entry_cost = self.notional * params["entry_cost_pct"] / 100
        self.exit_datetime = None
        self.exit_date = None
        self.call_exit_price = None
        self.put_exit_price = None
        self.exit_cost = None
        self.pnl_gross = None
        self.pnl_net = None
        self.pnl_pct = None
        self.exit_reason = None
        self.trade_id = None

    def to_dict(self):
        return {
            "stage": self.stage,
            "direction": self.direction,
            "status": self.status,
            "entry_datetime": self.entry_datetime,
            "entry_date": self.entry_date,
            "entry_expiry": self.entry_expiry,
            "exit_datetime": self.exit_datetime,
            "exit_date": self.exit_date,
            "call_strike": self.call_strike,
            "put_strike": self.put_strike,
            "call_entry_price": self.call_entry_price,
            "put_entry_price": self.put_entry_price,
            "call_exit_price": self.call_exit_price,
            "put_exit_price": self.put_exit_price,
            "call_units": self.call_units,
            "put_units": self.put_units,
            "notional": self.notional,
            "entry_cost": self.entry_cost,
            "exit_cost": self.exit_cost,
            "pnl_gross": self.pnl_gross,
            "pnl_net": self.pnl_net,
            "pnl_pct": self.pnl_pct,
            "exit_reason": self.exit_reason,
            "trade_id": self.trade_id,
            "entry_gamma_pair": self.entry_gamma_pair,
            "entry_theta_pair": self.entry_theta_pair,
            "entry_iv_percentile": self.entry_iv_percentile,
            "num_lots": self.num_lots,
            "margin_used": self.margin_used,
            "hmm_regime_entry": getattr(self, "hmm_regime_entry", None),
            "cond_vol_garch_entry": getattr(self, "cond_vol_garch_entry", None),
            "rv_forecast_har_entry": getattr(self, "rv_forecast_har_entry", None),
            "k_var_entry": getattr(self, "k_var_entry", None),
        }


def compute_short_straddle_mtm(position, current_call_price, current_put_price):
    """Short straddle: profit when premium falls. P&L = proceeds - buyback."""
    buyback = position.call_units * current_call_price + position.put_units * current_put_price
    proceeds = position.notional
    pnl_gross = proceeds - buyback
    # DIAGNOSTIC: Expiry Day slippage penalty (Issue B)
    cost_base = position.params["exit_cost_pct"]
    if position.entry_expiry is not None:
        if current_call_price == 0 or current_put_price == 0 or position.entry_expiry.date() == pd.Timestamp(position.entry_date).date():
            # Rough proxy for expiry day or deep ITM/OTM liquidity risk
            cost_base *= 2.0
    exit_cost = buyback * cost_base / 100
    pnl_net = pnl_gross - position.entry_cost - exit_cost
    pnl_pct = (pnl_net / proceeds) * 100
    return pnl_pct, pnl_net, pnl_gross, exit_cost


def check_exit_short(position, current_bar, current_time):
    # Issue 4.2: Check stop-loss against bar HIGH (worst-case intrabar premium for short seller)
    high_call = current_bar.get("high_call", current_bar["price_call"])
    high_put  = current_bar.get("high_put",  current_bar["price_put"])
    pnl_pct_worst, _, _, _ = compute_short_straddle_mtm(
        position, high_call, high_put
    )
    if pnl_pct_worst <= -position.params["stop_loss_pct"]:
        # Stop triggered intrabar — use close price for actual fill (conservative)
        call_price = current_bar["price_call"]
        put_price  = current_bar["price_put"]
        pnl_pct, pnl_net, pnl_gross, exit_cost = compute_short_straddle_mtm(
            position, call_price, put_price
        )
        return True, "stop_loss", pnl_pct, pnl_net, pnl_gross, exit_cost, call_price, put_price
    
    # Normal checks against close price (for profit target and time exits)
    call_price = current_bar["price_call"]
    put_price = current_bar["price_put"]
    pnl_pct, pnl_net, pnl_gross, exit_cost = compute_short_straddle_mtm(
        position, call_price, put_price
    )
    if pnl_pct >= position.params["profit_target_pct"]:
        return True, "profit_target", pnl_pct, pnl_net, pnl_gross, exit_cost, call_price, put_price
    soft = dt_time.fromisoformat(position.params["soft_exit_time"])
    if current_time >= soft and pnl_pct > 0:
        return True, "soft_exit_positive", pnl_pct, pnl_net, pnl_gross, exit_cost, call_price, put_price
    hard = dt_time.fromisoformat(position.params["hard_exit_time"])
    if current_time >= hard:
        return True, "hard_exit", pnl_pct, pnl_net, pnl_gross, exit_cost, call_price, put_price
    return False, None, pnl_pct, pnl_net, pnl_gross, exit_cost, call_price, put_price


def close_position_short(position, exit_datetime, exit_reason, pnl_pct, pnl_net, pnl_gross, exit_cost,
                         hard_exit_cutoff=None, params=None, call_price=None, put_price=None):
    if hard_exit_cutoff is not None and params is not None:
        exit_datetime, pnl_pct, pnl_net, pnl_gross = cap_exit_for_recording(
            position, exit_datetime, pnl_pct, pnl_net, pnl_gross, exit_cost, hard_exit_cutoff, params
        )
    position.status = "closed"
    position.exit_datetime = exit_datetime
    position.exit_date = exit_datetime.date() if hasattr(exit_datetime, "date") else exit_datetime
    position.pnl_pct = pnl_pct
    position.pnl_net = pnl_net
    position.pnl_gross = pnl_gross
    position.exit_cost = exit_cost
    position.exit_reason = exit_reason
    if call_price is not None:
        position.call_exit_price = call_price
    if put_price is not None:
        position.put_exit_price = put_price
    return position


# -----------------------------------------------------------------------------
# ENTRY FILTERS
# -----------------------------------------------------------------------------


def prefilter_day_candidates(day_df, params):
    """
    Apply all static (time-invariant within a day) candidate filters.
    Called ONCE per trading day, not per bar.
    Returns dict: {datetime -> list of candidate dicts} for all bars in entry window.
    """
    entry_start = dt_time.fromisoformat(params.get("entry_start_time", "10:00:00"))
    entry_end   = dt_time.fromisoformat(params.get("entry_end_time", "13:00:00"))

    # Slice to entry window only
    window = day_df[
        (day_df["datetime"].dt.time >= entry_start) &
        (day_df["datetime"].dt.time <= entry_end)
    ].copy()

    if window.empty:
        return {}

    # Column normalisation for pairs parquet compatibility
    renames = {}
    if "price_call" not in window.columns and "close_call" in window.columns:
        renames["close_call"] = "price_call"
    if "price_put" not in window.columns and "close_put" in window.columns:
        renames["close_put"] = "price_put"
    if "price_call" not in window.columns and "price_call_c" in window.columns:
        renames["price_call_c"] = "price_call"
    if "price_put" not in window.columns and "price_put_p" in window.columns:
        renames["price_put_p"] = "price_put"
    if renames:
        window = window.rename(columns=renames)

    if "price_call" not in window.columns or "price_put" not in window.columns:
        return {}

    # --- Static filters (apply once across all bars) ---
    if "DTE" in window.columns and "dte_max" in params:
        window = window[window["DTE"] <= params["dte_max"]]

    if params.get("pair_type_filter") and "pair_type" in window.columns:
        window = window[window["pair_type"] == params["pair_type_filter"]]

    if "moneyness_pts" in window.columns and "moneyness_max_pts" in params:
        window = window[window["moneyness_pts"].abs() <= params["moneyness_max_pts"]]
    elif "moneyness_call_pts" in window.columns and "moneyness_put_pts" in window.columns and "moneyness_max_pts" in params:
        window = window[(window["moneyness_call_pts"].abs() <= params["moneyness_max_pts"]) & 
                        (window["moneyness_put_pts"].abs() <= params["moneyness_max_pts"])]

    if "delta_pair" in window.columns and "delta_max" in params:
        window = window[window["delta_pair"].abs() <= params["delta_max"]]

    if params.get("min_volume_per_leg", 0) > 0:
        for col in ["volume_call", "volume_put"]:
            if col in window.columns:
                window = window[window[col] >= params["min_volume_per_leg"]]

    if params.get("min_oi_per_leg", 0) > 0:
        for col in ["oi_call", "oi_put", "open_interest_call", "open_interest_put"]:
            if col in window.columns:
                window = window[window[col] >= params["min_oi_per_leg"]]

    if params.get("theta_gamma_min") is not None and "gamma_pair" in window.columns and "theta_pair" in window.columns:
        g = window["gamma_pair"]
        window = window[(g > 0) & (window["theta_pair"].abs() / g >= params["theta_gamma_min"])]

    if params.get("gamma_percentile_min") is not None and "gamma_pair" in window.columns:
        gq = params.get("_gamma_global_q")
        if gq is not None:
            window = window[window["gamma_pair"] >= gq]
        else:
            q = window["gamma_pair"].quantile(params["gamma_percentile_min"] / 100)
            window = window[window["gamma_pair"] >= q]
            
    if params.get("gamma_pair_min") is not None and "gamma_pair" in window.columns:
        window = window[window["gamma_pair"] >= params["gamma_pair_min"]]
    if params.get("theta_pair_max") is not None and "theta_pair" in window.columns:
        window = window[window["theta_pair"] <= params["theta_pair_max"]]

    spread_proxy_max = params.get("max_bid_ask_spread_proxy_pct")
    if spread_proxy_max is not None:
        if "high_call" in window.columns and "low_call" in window.columns:
            spread_call = (window["high_call"] - window["low_call"]) / window["price_call"].clip(lower=1e-6)
            window = window[spread_call <= spread_proxy_max]
        if "high_put" in window.columns and "low_put" in window.columns:
            spread_put = (window["high_put"] - window["low_put"]) / window["price_put"].clip(lower=1e-6)
            window = window[spread_put <= spread_proxy_max]

    if window.empty:
        return {}

    # Build datetime-keyed dict for O(1) bar lookup
    window["_dt"] = window["datetime"]
    result = {}
    for dt, grp in window.groupby("_dt"):
        result[dt] = grp.drop(columns=["_dt"]).to_dict("records")

    return result


def apply_bar_filters(prefiltered_day, current_datetime, params):
    """
    Apply price-dependent bar-level filters to pre-filtered candidates.
    Called once per bar — only checks min_premium_per_leg (price changes bar-to-bar).
    Returns list of candidate dicts.
    """
    candidates = prefiltered_day.get(current_datetime, [])
    if not candidates:
        return []

    min_prem = params.get("min_premium_per_leg", 0)
    if min_prem > 0:
        # Incorporate open_call check as it is what original applied
        candidates = [
            c for c in candidates
            if c.get("open_call", c.get("price_call", 0)) >= min_prem and c.get("open_put", c.get("price_put", 0)) >= min_prem
        ]

    return candidates




def apply_vol_filters(candidates, current_date, params,
                      vol_today, vol_prev,
                      garch_cond_vol_today, har_forecast_today, hmm_regime_today,
                      svi_deviation_today=None,
                      vol_skew_today=None,
                      k_var_today=None,
                      term_structure_today=None,
                      rv_rolling_today=None):
    """Apply daily-level volatility and regime filters to candidates.

    Existing filters: rv_early_percentile_min, rv_tercile_min, avoid_jump_regimes, 0-DTE pattern.
    New Phase 5/7 filters (all disabled by default via PARAMS):
      - garch_max_cond_vol   : skip entry when GARCH cond vol > threshold
      - har_rv_filter_enabled: skip entry when IV² < HAR-RV forecast (no overpricing)
      - hmm_max_regime       : skip entry when HMM regime > threshold
    """
    if not candidates:
        return candidates

    # ─── Pull daily scalars from precomputed dicts ──────────────────────────────
    rv_early_pct = vol_today.get("rv_early_percentile") # T computed intraday
    rv_tercile   = vol_prev.get("rv_tercile")
    jump_flag    = vol_prev.get("jump_flag", False)

    # ─── §1.7: RV Tercile Maximum — day-level block ──────────────────────────
    rv_tercile_max = params.get("rv_tercile_max")
    if rv_tercile_max is not None and rv_tercile is not None:
        if not np.isnan(float(rv_tercile)) and float(rv_tercile) > rv_tercile_max:
            return []  # day-level block: RV tercile too high

    # ─── §1.8: IV Term Structure Slope — day-level block ─────────────────────
    ts_min = params.get("min_iv_term_structure_slope")
    if ts_min is not None and term_structure_today is not None:
        if not np.isnan(term_structure_today) and term_structure_today < ts_min:
            return []  # vol term structure in backwardation — do not sell variance

    # ─── §1.3: RV Spike / Volatility Shock — day-level block ─────────────────
    rv_spike_max = params.get("rv_spike_ratio_max")
    if rv_spike_max is not None:
        rv_early_today = vol_today.get("rv_early")
        rv_prev_day    = vol_prev.get("rv") if vol_prev else None
        if rv_early_today is not None and rv_prev_day is not None and rv_prev_day > 0:
            if not (np.isnan(rv_early_today) or np.isnan(rv_prev_day)):
                if rv_early_today / rv_prev_day > rv_spike_max:
                    return []  # entire day blocked — volatility spike detected

    # ─── Priority 11: Behavioral Sentiment Extraction ────────────────────────
    # (Removed pursuant to AG implementation plan)

    # 0-DTE Dynamic RV Tercile Filter constraint check
    def check_dynamic_0dte(cand):
        if pd.isna(cand.get("expiry_date")):
            return True
        dte = (pd.to_datetime(cand["expiry_date"]).date() - current_date).days
        if dte == 0 and rv_tercile is not None:
            hour = cand["datetime"].hour
            if rv_tercile == 2.0 and hour < 12:
                return False
            if rv_tercile == 0.0 and hour >= 12:
                return False
        return True

    filtered_candidates_list = []
    for c in candidates:
        # ── Existing vol filters ───────────────────────────────────────────
        if params.get("rv_early_percentile_min") is not None and rv_early_pct is not None:
            if rv_early_pct < params["rv_early_percentile_min"]:
                continue
        if params.get("rv_tercile_min") is not None and rv_tercile is not None:
            if rv_tercile < params["rv_tercile_min"]:
                continue
        if params.get("avoid_jump_regimes", False) and jump_flag:
            continue
        if not check_dynamic_0dte(c):
            continue

        # ── New Phase 5: GARCH conditional vol filter ─────────────────────
        garch_max = params.get("garch_max_cond_vol")
        if garch_max is not None and garch_cond_vol_today is not None:
            if not np.isnan(garch_cond_vol_today) and garch_cond_vol_today > garch_max:
                continue

        # ── IV/RV ratio gate ──────────────────────────────────────────────────
        # Only trade when ATM IV exceeds recent realised vol by the threshold factor.
        # Both sides are in annualised vol units: candidate_iv (decimal) vs sqrt(rv_rolling_30d).
        iv_rv_threshold = params.get("iv_rv_ratio_threshold")
        if iv_rv_threshold is not None:
            if rv_rolling_today is None:
                continue # STRICT BLOCK: filter enabled but data missing
            candidate_iv = c.get("mean_iv") or c.get("iv_call") or c.get("iv")
            if candidate_iv is not None and not np.isnan(float(candidate_iv)):
                rv_vol_today = np.sqrt(rv_rolling_today)   # convert variance → vol units
                if float(candidate_iv) < iv_rv_threshold * rv_vol_today:
                    continue   # IV does not exceed recent RV by required margin; skip

        # ── New Phase 5: HAR-RV overpricing filter ────────────────────────
        #   Only trade when IV² > HAR-RV forecast (variance genuinely overpriced)
        if params.get("har_rv_filter_enabled", False):
            if har_forecast_today is None or np.isnan(har_forecast_today) or har_forecast_today <= 0:
                continue # STRICT BLOCK: filter enabled but data missing
            
            # Get IV for this candidate
            candidate_iv = c.get("mean_iv") or c.get("iv_call") or c.get("iv")
            if candidate_iv is not None and not np.isnan(float(candidate_iv)):
                iv_sq = float(candidate_iv) ** 2
                if iv_sq < har_forecast_today:
                    continue  # IV² does not exceed HAR-RV forecast
                    


        # ── New Phase 7: HMM regime filter ───────────────────────────────
        if params.get("hmm_max_regime") is not None:
            if hmm_regime_today is None or np.isnan(float(hmm_regime_today)):
                continue  # No regime data → treat as unclassified, do not trade
            if int(hmm_regime_today) > int(params["hmm_max_regime"]):
                continue

        # ── Model-free VRP gate (Issue 2.1): only trade when IV² > K_var ──
        if params.get("use_model_free_vrp", False):
            if k_var_today is None or np.isnan(k_var_today):
                continue  # STRICT BLOCK: filter enabled but data missing
            
            candidate_iv = c.get("iv") or c.get("mean_iv") or c.get("iv_call")
            if candidate_iv is not None and not np.isnan(float(candidate_iv)):
                iv_sq_annual = float(candidate_iv) ** 2
                if iv_sq_annual <= k_var_today:
                    continue  # no VRP edge; IV not overpriced relative to variance swap

        # ── SVI Surface Deviation filter ──────────────────────────────
        svi_min = params.get("svi_deviation_min")
        svi_max = params.get("svi_deviation_max")
        if svi_deviation_today is not None and not np.isnan(svi_deviation_today):
            if svi_min is not None and svi_deviation_today < svi_min:
                continue  # ATM IV too far below SVI fair value
            if svi_max is not None and svi_deviation_today > svi_max:
                continue  # ATM IV too far above SVI fair value (historically toxic right tail)

        # ── Volatility Skew Band filter ───────────────────────────────
        vol_skew_min = params.get("vol_skew_min")
        vol_skew_max = params.get("vol_skew_max")
        if vol_skew_min is not None and vol_skew_max is not None and vol_skew_today is not None:
            if not np.isnan(vol_skew_today):
                if vol_skew_today < vol_skew_min or vol_skew_today > vol_skew_max:
                    continue

        filtered_candidates_list.append(c)

    # ── Layer 3: Regime-conditional pair type selection ───────────────────────
    # Runs after all per-candidate filters. Selects pair type based on HMM regime
    # or blocks trading entirely in the high-vol / crash regime.
    if params.get("regime_conditional", False) and hmm_regime_today is not None:
        try:
            regime = int(float(hmm_regime_today))
        except (ValueError, TypeError):
            regime = 0  # default to low-vol regime on parse failure

        regime_flat     = params.get("regime_flat",     2)
        regime_straddle = params.get("regime_straddle", 0)
        regime_strangle = params.get("regime_strangle", 1)

        if regime == regime_flat:
            # High-vol / crash regime: stand aside entirely
            return []

        # Select target pair type for this regime
        if regime == regime_straddle:
            target_type = "straddle"
        elif regime == regime_strangle:
            target_type = "strangle"
        else:
            target_type = None  # unknown regime — trade all

        if target_type is not None and filtered_candidates_list:
            typed = [c for c in filtered_candidates_list
                     if c.get("pair_type") == target_type]
            # Only restrict if candidates of the target type exist.
            # If the regime says straddle but no straddles are available this bar,
            # fall through with the full filtered list rather than returning empty.
            if typed:
                filtered_candidates_list = typed

    return filtered_candidates_list


# -----------------------------------------------------------------------------
# BACKTEST LOOP
# -----------------------------------------------------------------------------


def run_backtest_short(df, params, research_df, iv_lookup=None, vol_df=None,
                       garch_df=None, har_df=None, hmm_df=None, var_swap_df=None,
                       svi_df=None, vol_skew_df=None):
    from _config import LIVE_TRADING_START, get_backtest_end_date
    import datetime as _dt
    _live_start = _dt.date.fromisoformat(LIVE_TRADING_START)
    _end_date   = get_backtest_end_date()   # None for NIFTY; date for BANKNIFTY/FINNIFTY

    def _in_range(d):
        if d < _live_start:
            return False
        if _end_date is not None and d > _end_date:
            return False
        return True

    if isinstance(df, dict):
        unique_dates = sorted(d for d in df.keys() if _in_range(d))
    else:
        unique_dates = sorted(d for d in df["date"].dt.date.unique() if _in_range(d))
    total_days = len(unique_dates)
    open_positions = []
    all_closed_trades = []
    daily_stats = []
    starting_capital = params["starting_capital"]
    prev_day_account = starting_capital
    trade_id_counter = 1
    prev_day_close = None

    # Pre-group data by date for O(1) day-level lookups
    # Support pre-grouped dictionaries to avoid O(N) grouping in sensitivity loops
    if isinstance(df, dict):
        day_groups_conv = df
    else:
        df["_date_key"] = df["date"].dt.date
        day_groups_conv = {d: g for d, g in df.groupby("_date_key")}

    if isinstance(research_df, dict):
        day_groups_research = research_df
    else:
        research_df["_date_key"] = research_df["date"].dt.date
        day_groups_research = {d: g for d, g in research_df.groupby("_date_key")}
        
    iv_pct_dict = {}
    if iv_lookup is not None and not iv_lookup.empty:
        for _, row in iv_lookup.iterrows():
            d = row["date"].date() if hasattr(row["date"], "date") else pd.Timestamp(row["date"]).date()
            iv_pct_dict[d] = row["iv_percentile"]

    # Precompute scalars for O(1) loop lookups
    vol_dict_today = {}
    vol_dict_prev = {}
    if vol_df is not None:
        v_sorted = vol_df.sort_values("date")
        v_grouped = v_sorted.groupby(v_sorted["date"].dt.date).last()
        v_dates = list(v_grouped.index)
        for i, d in enumerate(v_dates):
            vol_dict_today[d] = v_grouped.loc[d].to_dict()
            if i > 0:
                vol_dict_prev[d] = v_grouped.loc[v_dates[i-1]].to_dict()

    def to_daily_dict(df, col):
        if df is None: return {}
        return dict(zip(df["date"].dt.date, df[col]))
    
    garch_dict = to_daily_dict(garch_df, "cond_vol_garch") if params.get("garch_max_cond_vol") is not None else {}
    har_dict = to_daily_dict(har_df, "rv_forecast_har") if params.get("har_rv_filter_enabled", False) else {}
    hmm_dict = to_daily_dict(hmm_df, "regime") if hmm_df is not None else {}
    svi_dict = to_daily_dict(svi_df, "svi_deviation") if svi_df is not None else {}
    skew_dict = to_daily_dict(vol_skew_df, "vol_skew") if vol_skew_df is not None else {}

    # IV term structure slope daily lookup (§1.8)
    ts_dict = {}
    ts_path = iv_term_structure_parquet()
    if ts_path.exists():
        _ts_df = pd.read_parquet(ts_path)
        _ts_df["date"] = pd.to_datetime(_ts_df["date"])
        ts_dict = to_daily_dict(_ts_df, "term_structure_slope")

    # Dealer gamma proxy daily lookup (§1.9 — diagnostic only, not a filter yet)
    gex_dict = {}
    gex_path = dealer_gamma_parquet()
    if gex_path.exists():
        _gex_df = pd.read_parquet(gex_path)
        _gex_df["date"] = pd.to_datetime(_gex_df["date"])
        gex_dict = to_daily_dict(_gex_df, "gex_proxy")

    # Build rv_rolling_30d lookup
    rv_rolling_dict = {}
    if vol_df is not None and "rv_rolling_30d" in vol_df.columns:
        for _, row in vol_df.iterrows():
            d = pd.Timestamp(row["date"]).date()
            v = row.get("rv_rolling_30d")
            rv_rolling_dict[d] = float(v) if v is not None and not np.isnan(float(v)) else None

    # Macro event dates calendar (§1.11)
    macro_event_dates = set()
    if params.get("skip_macro_event_days", False):
        try:
            from macro_event_dates import MACRO_EVENT_DATES
            macro_event_dates = MACRO_EVENT_DATES
        except ImportError:
            pass  # calendar module not yet populated

    # Build K_var daily lookup using nearest expiry per date (Issue 2.1)
    k_var_dict = {}
    if var_swap_df is not None:
        for d, grp in var_swap_df.groupby(var_swap_df["date"].dt.date):
            valid = grp[grp["K_var"].notna()]
            if len(valid) > 0:
                nearest = valid.sort_values("T_years").iloc[0]
                k_var_dict[d] = float(nearest["K_var"])
            else:
                k_var_dict[d] = None

    for day_idx, current_date in enumerate(unique_dates):
        if day_idx % 100 == 0:
            print(f"[{current_date}] Processing day {day_idx}/{total_days}...")
            
        day_df = day_groups_conv.get(current_date)
        if day_df is None:
            continue
        day_research_df = day_groups_research.get(current_date)
        if day_research_df is None or len(day_research_df) == 0:
            continue
            
        vol_today = vol_dict_today.get(current_date, {})
        vol_prev = vol_dict_prev.get(current_date, {})
        garch_cond_vol_today = garch_dict.get(current_date)
        har_forecast_today = har_dict.get(current_date)
        hmm_regime_today = hmm_dict.get(current_date)
        vol_skew_today = skew_dict.get(current_date)
        k_var_today = k_var_dict.get(current_date)
        rv_rolling_today = rv_rolling_dict.get(current_date)
        day_research_idx = build_research_index(day_research_df)
        if (day_idx + 1) % 50 == 0 and params.get("verbose", True):
            print(f"   Day {day_idx + 1}/{total_days} ({current_date})")
        day_entry_count = 0
        day_exit_count = 0
        can_trade_today = True
        day_timestamps = sorted(day_research_df["datetime"].unique())
        hard_exit_time = dt_time.fromisoformat(params["hard_exit_time"])

        # §1.6: Jump Day Block — block all entries on days following a jump_flag=1 day
        if params.get("avoid_jump_regimes", False):
            prior_jump = vol_prev.get("jump_flag") if vol_prev else None
            if prior_jump is not None and int(prior_jump) == 1:
                can_trade_today = False
                if params.get("verbose"):
                    print(f"[{current_date}] Jump day cooldown active. Trading disabled.")

        # §1.11: Macro Event Day Block
        if params.get("skip_macro_event_days", False) and str(current_date) in macro_event_dates:
            can_trade_today = False
            if params.get("verbose"):
                print(f"[{current_date}] Macro event day. Trading disabled.")

        hard_exit_cutoff = pd.Timestamp(
            datetime.combine(current_date, hard_exit_time)
        )
        today_closed_pnl = 0.0  # incremental accumulator — avoids O(n²) scan
        
        # Systemic Gap Override Filter
        if params.get("overnight_gap_max_pct") is not None and prev_day_close is not None and len(day_df) > 0:
            first_bar_spot = day_df.iloc[0].get("underlying_close")
            if first_bar_spot is not None and prev_day_close > 0:
                gap_pct = abs(first_bar_spot - prev_day_close) / prev_day_close
                if gap_pct > params["overnight_gap_max_pct"]:
                    can_trade_today = False
                    if params.get("verbose"):
                        print(f"[{current_date}] Systemic Gap detected ({gap_pct*100:.2f}%). Trading disabled for the day.")

        # §1.4/1.5: Intraday spot tracking for momentum/range gates
        day_open_spot = day_df.iloc[0].get("underlying_close") if len(day_df) > 0 else None
        day_high_spot = day_open_spot
        day_low_spot  = day_open_spot

        # Pre-filter static candidates once for the whole day
        day_prefiltered = prefilter_day_candidates(day_df, params)

        for current_datetime in day_timestamps:
            current_time = current_datetime.time()

            # Lazy unrealized MTM — only compute if approaching daily loss threshold
            daily_loss_threshold = prev_day_account * (params.get("daily_loss_limit_pct", 0) / 100)
            _skip_unrealized = (today_closed_pnl > -daily_loss_threshold * 0.5)

            if _skip_unrealized or not open_positions:
                total_pnl_today = today_closed_pnl
            else:
                today_unrealized = 0
                for pos in open_positions:
                    # Proper multi-day unrealized: use current minute price for all open positions
                    call_p, put_p, _ = get_position_prices_from_research(
                        day_research_idx, pos, current_datetime
                    )
                    if call_p is not None and put_p is not None:
                        _, mtm, _, _ = compute_short_straddle_mtm(pos, call_p, put_p)
                        today_unrealized += mtm
                total_pnl_today = today_closed_pnl + today_unrealized

            # Active compounding equity state
            if params.get("compounding_enabled", True):
                active_equity = prev_day_account + total_pnl_today
            else:
                active_equity = starting_capital + total_pnl_today

            if can_trade_today and total_pnl_today < -daily_loss_threshold:
                # CRITICAL FIX: Disable new entries but DO NOT skip the exit checks!
                can_trade_today = False
                if params.get("verbose"):
                    print(f"[{current_datetime}] Daily loss limit hit (₹{total_pnl_today:,.0f}). Kill switch activated.")
                
            # If limit hit, we proceed to exit checks below to ensure stop-losses/targets/force-closes are processed.

            past_hard_exit = current_time >= hard_exit_time

            for position in open_positions[:]:
                call_price, put_price, eval_dt = get_position_prices_from_research(
                    day_research_idx, position, current_datetime
                )
                if call_price is None or put_price is None:
                    if past_hard_exit:
                        call_price, put_price, exit_dt = get_position_prices_from_research(
                            day_research_idx, position, hard_exit_cutoff
                        )
                        if call_price is not None and put_price is not None:
                            pnl_pct, pnl_net, pnl_gross, exit_cost = compute_short_straddle_mtm(
                                position, call_price, put_price
                            )
                            close_position_short(
                                position, exit_dt, "hard_exit",
                                pnl_pct, pnl_net, pnl_gross, exit_cost,
                                hard_exit_cutoff=hard_exit_cutoff, params=params,
                                call_price=call_price, put_price=put_price,
                            )
                            all_closed_trades.append(position)
                            open_positions.remove(position)
                            today_closed_pnl += position.pnl_net
                            day_exit_count += 1
                    continue
                eval_bar = {"price_call": call_price, "price_put": put_price}
                should_exit, reason, pnl_pct, pnl_net, pnl_gross, exit_cost, c, p = check_exit_short(
                    position, eval_bar, current_time
                )
                # If daily limit was hit, force close this position now relative to this bar
                force_close_due_to_limit = not can_trade_today and total_pnl_today < -daily_loss_threshold
                
                if should_exit or force_close_due_to_limit:
                    this_reason = reason if should_exit else "daily_loss_limit"
                    eval_ts = pd.Timestamp(eval_dt) if not isinstance(eval_dt, pd.Timestamp) else eval_dt
                    if eval_ts > hard_exit_cutoff:
                        call_price, put_price, exit_dt = get_position_prices_from_research(
                            day_research_idx, position, hard_exit_cutoff
                        )
                        if call_price is not None and put_price is not None:
                            pnl_pct, pnl_net, pnl_gross, exit_cost = compute_short_straddle_mtm(
                                position, call_price, put_price
                            )
                            c, p = call_price, put_price
                            eval_dt = exit_dt
                    close_position_short(
                        position, eval_dt, this_reason,
                        pnl_pct, pnl_net, pnl_gross, exit_cost,
                        hard_exit_cutoff=hard_exit_cutoff, params=params,
                        call_price=c, put_price=p,
                    )
                    all_closed_trades.append(position)
                    open_positions.remove(position)
                    today_closed_pnl += position.pnl_net
                    day_exit_count += 1

            if can_trade_today:
                # §1.4/1.5: Update rolling intraday spot and check momentum/range gates
                _cur_spot = None
                if len(day_df) > 0:
                    _bar_mask = day_df["datetime"] == current_datetime
                    if _bar_mask.any():
                        _cur_spot = day_df.loc[_bar_mask, "underlying_close"].iloc[0] if "underlying_close" in day_df.columns else None
                if _cur_spot is not None:
                    if day_high_spot is None or _cur_spot > day_high_spot:
                        day_high_spot = _cur_spot
                    if day_low_spot is None or _cur_spot < day_low_spot:
                        day_low_spot = _cur_spot

                # §1.4: Intraday momentum gate — skip entry if spot drifted too far from open
                _skip_entry = False
                momentum_max = params.get("max_open_to_entry_move_pct")
                if momentum_max is not None and day_open_spot is not None and day_open_spot > 0 and _cur_spot is not None:
                    if abs(_cur_spot - day_open_spot) / day_open_spot > momentum_max:
                        _skip_entry = True

                # §1.5: Intraday range expansion gate — skip entry if range exceeded threshold
                range_max = params.get("max_intraday_range_pct")
                if not _skip_entry and range_max is not None and day_open_spot is not None and day_open_spot > 0:
                    if day_high_spot is not None and day_low_spot is not None:
                        if (day_high_spot - day_low_spot) / day_open_spot > range_max:
                            _skip_entry = True

                if not _skip_entry:
                    candidates = apply_bar_filters(day_prefiltered, current_datetime, params)
                    # Apply daily-cached vol + regime filters
                    candidates = apply_vol_filters(
                        candidates, current_date, params,
                        vol_today=vol_today,
                        vol_prev=vol_prev,
                        garch_cond_vol_today=garch_cond_vol_today,
                        har_forecast_today=har_forecast_today,
                        hmm_regime_today=hmm_regime_today,
                        svi_deviation_today=svi_dict.get(current_date),
                        vol_skew_today=vol_skew_today,
                        k_var_today=k_var_today,
                        term_structure_today=ts_dict.get(current_date),
                        rv_rolling_today=rv_rolling_today,
                    )
                
                    candidates = filter_candidates_by_iv(
                        candidates, current_date, iv_pct_dict, 
                        params.get("iv_percentile_min", 0.0),
                        params.get("iv_percentile_max", 1.0)
                    )
                

                    if candidates:
                        best = select_best_candidate(candidates)
                        if best is not None:
                            max_pos = params.get("max_concurrent_positions", 60)
                            if len(open_positions) >= max_pos:
                                continue  # at capacity; skip this candidate

                            # Issue 4.1: 1-bar execution delay.
                            # Signal detected on bar t → execute at OPEN of bar t+1
                            next_bar_time = current_datetime + pd.Timedelta(minutes=1)
                            call_next_price = None
                            put_next_price = None
                            # Look up next bar's open from research index
                            c_strike = best["K_call"]
                            p_strike = best["K_put"]
                            exp_norm = pd.Timestamp(best.get("expiry_date")).normalize() if best.get("expiry_date") is not None else None
                            if exp_norm is not None:
                                for right_str, strike, attr in [("Call", c_strike, "call"), ("CALL", c_strike, "call"), ("Put", p_strike, "put"), ("PUT", p_strike, "put")]:
                                    key = (strike, right_str, exp_norm)
                                    bars = day_research_idx.get(key)
                                    if bars:
                                        for dt_val, price_val in bars:
                                            if dt_val >= np.datetime64(next_bar_time):
                                                if attr == "call" and call_next_price is None:
                                                    call_next_price = price_val
                                                elif attr == "put" and put_next_price is None:
                                                    put_next_price = price_val
                                                break
                            if call_next_price is None or put_next_price is None:
                                continue  # No next bar available (end of session), skip entry
                            # Issue 4.3: Bid-adjusted fill for premium seller
                            spread_haircut = params.get("bid_ask_spread_pct", 0.005)
                            exec_call_price = call_next_price * (1 - spread_haircut)
                            exec_put_price  = put_next_price  * (1 - spread_haircut)
                            exec_best = {**best, "price_call": exec_call_price, "price_put": exec_put_price}
                        
                            # 2) Advanced Capital Sizing & Compounding Engine
                            # Base our utilization on active equity rather than stale starting capital
                            active_margin = sum(p.margin_used for p in open_positions)
                            max_utilizable_capital = active_equity / params.get("margin_buffer_pct", 1.20)
                            free_capital = max_utilizable_capital - active_margin
                        
                            margin_per_lot = calculate_required_margin(UNDERLYING, exec_best["underlying_close"], 1)
                        
                            max_trade_allotment = active_equity * params.get("max_trade_allocation_pct", 0.10)
                            trade_allocation = min(free_capital, max_trade_allotment)
                            num_lots = int(trade_allocation / margin_per_lot)
                        
                            if num_lots >= 1:
                                trade_margin = num_lots * margin_per_lot
                            
                                # 3) Enter Trade
                                new_pos = ShortPosition(
                                    exec_best, current_datetime,
                                    num_lots,
                                    params,
                                )
                                new_pos.margin_used = trade_margin
                                new_pos.entry_iv_percentile = get_iv_percentile_for_candidate(
                                    iv_pct_dict, current_date, best
                                )
                                new_pos.trade_id = trade_id_counter
                                # ── Phase D: attach new VRP/regime metadata at entry ──
                                if hmm_df is not None:
                                    h_row = hmm_df[hmm_df["date"].dt.date == current_date]
                                    if len(h_row) > 0:
                                        _regime = h_row.iloc[0].get("regime")
                                        new_pos.hmm_regime_entry = int(_regime) if pd.notna(_regime) else None
                                    else:
                                        new_pos.hmm_regime_entry = None
                                else:
                                    new_pos.hmm_regime_entry = None
                                if garch_df is not None:
                                    g_row = garch_df[garch_df["date"].dt.date == current_date]
                                    new_pos.cond_vol_garch_entry = float(g_row.iloc[0].get("cond_vol_garch", np.nan)) if len(g_row) > 0 else None
                                else:
                                    new_pos.cond_vol_garch_entry = None
                                if har_df is not None:
                                    h_row = har_df[har_df["date"].dt.date == current_date]
                                    new_pos.rv_forecast_har_entry = float(h_row.iloc[0].get("rv_forecast_har", np.nan)) if len(h_row) > 0 else None
                                else:
                                    new_pos.rv_forecast_har_entry = None
                                if var_swap_df is not None and new_pos.entry_expiry is not None:
                                    exp_norm = pd.Timestamp(new_pos.entry_expiry).normalize()
                                    d_norm   = pd.Timestamp(current_date).normalize()
                                    vs_row   = var_swap_df[
                                        (var_swap_df["date"] == d_norm) &
                                        (var_swap_df["expiry_date"] == exp_norm)
                                    ]
                                    new_pos.k_var_entry = float(vs_row.iloc[0].get("K_var", np.nan)) if len(vs_row) > 0 else None
                                else:
                                    new_pos.k_var_entry = None
                                # ─────────────────────────────────────────────────
                                trade_id_counter += 1
                                open_positions.append(new_pos)
                                day_entry_count += 1
                            else:
                                if params.get("verbose"):
                                    print(f"[{current_datetime}] Skipped: Low Margin (Free: {free_capital:,.0f}, Req: {margin_per_lot:,.0f})")

        hard_exit_cutoff_eod = pd.Timestamp(
            datetime.combine(current_date, dt_time.fromisoformat(params["hard_exit_time"]))
        )
        for position in open_positions[:]:
            if position.entry_date == current_date:
                call_price, put_price, bar_dt = get_position_prices_from_research(
                    day_research_idx, position, hard_exit_cutoff_eod
                )
                if call_price is not None and put_price is not None:
                    pnl_pct, pnl_net, pnl_gross, exit_cost = compute_short_straddle_mtm(
                        position, call_price, put_price
                    )
                    close_position_short(
                        position, bar_dt, "eod_force_close",
                        pnl_pct, pnl_net, pnl_gross, exit_cost,
                        hard_exit_cutoff=hard_exit_cutoff_eod, params=params,
                        call_price=call_price, put_price=put_price,
                    )
                    all_closed_trades.append(position)
                    open_positions.remove(position)
                    today_closed_pnl += position.pnl_net
                    day_exit_count += 1
                else:
                    open_positions.remove(position)

        # CRITICAL SAFETY: No overnight positions allowed.
        # Force close any remaining positions at the end of the day's minute loop.
        if open_positions:
            last_dt = day_timestamps[-1]
            for position in open_positions[:]:
                call_price, put_price, exit_dt = get_position_prices_from_research(
                    day_research_idx, position, last_dt
                )
                if call_price is not None and put_price is not None:
                    pnl_pct, pnl_net, pnl_gross, exit_cost = compute_short_straddle_mtm(
                        position, call_price, put_price
                    )
                    close_position_short(
                        position, exit_dt, "eod_force_close",
                        pnl_pct, pnl_net, pnl_gross, exit_cost,
                        hard_exit_cutoff=hard_exit_cutoff, params=params,
                        call_price=call_price, put_price=put_price,
                    )
                    all_closed_trades.append(position)
                    open_positions.remove(position)
                    today_closed_pnl += position.pnl_net
                    day_exit_count += 1

        today_pnl = today_closed_pnl
        # MTM Carry-over: Final account value for today includes realized P&L and any remaining unrealized P&L
        daily_stats.append({
            "date": current_date,
            "entries": day_entry_count,
            "exits": day_exit_count,
            "pnl": today_pnl, # reported as realized for the day
            "num_trades": day_exit_count,
            "account_value": active_equity,
        })
        # The starting capital for tomorrow is today's closing account value (NLV)
        if params.get("compounding_enabled", True):
            prev_day_account = prev_day_account + today_pnl
            
        # Record prev day close for the Gap Filter next morning
        if len(day_df) > 0:
            last_close = day_df.iloc[-1].get("underlying_close")
            if last_close is not None:
                prev_day_close = last_close

    return all_closed_trades, daily_stats

from _config import RISK_FREE_RATE

def analyze_performance_short(trades, daily_stats):
    if not trades:
        print("\nNo trades executed.")
        return None
    df_all = pd.DataFrame([t.to_dict() for t in trades])
    total_pnl = df_all["pnl_net"].sum()
    total_trades = len(df_all)
    winners = df_all[df_all["pnl_net"] > 0]
    losers = df_all[df_all["pnl_net"] <= 0]
    win_rate = len(winners) / total_trades * 100 if total_trades > 0 else 0
    avg_win = winners["pnl_net"].mean() if len(winners) > 0 else 0
    avg_loss = losers["pnl_net"].mean() if len(losers) > 0 else 0
    
    cum = df_all["pnl_net"].cumsum()
    max_dd = (cum - cum.cummax()).min()

    # Calculate Proper Sharpe, Sortino, Calmar, P-Value from Daily Returns
    if daily_stats:
        daily_df = pd.DataFrame(daily_stats)
        starting_cap = PARAMS.get("starting_capital", 50000000)
        
        if PARAMS.get("compounding_enabled", True) and "account_value" in daily_df.columns:
            # Geometric Returns
            prev_eq = daily_df["account_value"].shift(1).fillna(starting_cap)
            daily_ret = daily_df["pnl"] / prev_eq
            
            # Proper geometric drawdown
            eq_curve = daily_df["account_value"]
            peak = eq_curve.cummax()
            dd_pct = (eq_curve - peak) / peak
            max_dd_pct = abs(dd_pct.min())
        else:
            daily_ret = daily_df["pnl"] / starting_cap
            max_dd_pct = abs(max_dd) / starting_cap if starting_cap > 0 else 0
        
        # In institutional margin accounts, base capital sits in interest-bearing cash equivalents (T-bills) 
        # which acts as collateral. Thus, Total Return = Margin_Strategy_Return + Risk_Free_Return.
        # Excess Return = Total Return - Risk_Free_Return = Margin_Strategy_Return (daily_ret)
        excess_ret = daily_ret
        
        # Standard Annualized Sharpe: sqrt(252) * (mean_excess / std_excess)
        std_excess = excess_ret.std()
        if std_excess > 0:
            sharpe = (excess_ret.mean() / std_excess) * np.sqrt(252)
            t_stat = (excess_ret.mean() / std_excess) * np.sqrt(len(excess_ret))
            p_value = 1.0 - stats.t.cdf(t_stat, df=len(excess_ret)-1)
        else:
            sharpe = 0.0
            p_value = 1.0

        # ── Probabilistic Sharpe Ratio (Bailey & López de Prado, 2012) ──────
        # Adjusts Sharpe standard error for skewness and kurtosis of daily returns.
        skew_daily = float(excess_ret.skew())
        kurt_daily = float(excess_ret.kurtosis())  # pandas kurtosis = excess kurtosis
        n_daily = len(excess_ret)

        # De-annualise Sharpe for the PSR formula
        sr_daily = excess_ret.mean() / std_excess if std_excess > 0 else 0.0

        # PSR standard error: SE = sqrt[(1 - γ₃·SR + ((γ₄)/4)·SR²) / (n-1)]
        psr_var = (1.0 - skew_daily * sr_daily + (kurt_daily / 4.0) * sr_daily ** 2) / max(n_daily - 1, 1)
        if psr_var > 0:
            psr_se = np.sqrt(psr_var)
            psr_z = sr_daily / psr_se  # H₀: SR = 0
            psr_pvalue = 1.0 - stats.norm.cdf(psr_z)
        else:
            psr_pvalue = 1.0

        # Sortino Ratio (target = 0; downside deviation computed over ALL observations)
        downside_std = np.sqrt(np.mean(np.minimum(excess_ret, 0)**2))
        if downside_std > 0:
            sortino = (excess_ret.mean() / downside_std) * np.sqrt(252)
        else:
            sortino = 0.0

        # Calmar Ratio
        if max_dd_pct > 0:
            calmar = (excess_ret.mean() * 252) / max_dd_pct
        else:
            calmar = 0.0
    else:
        sharpe = 0.0
        sortino = 0.0
        calmar = 0.0
        p_value = 1.0
        psr_pvalue = 1.0
        skew_daily = 0.0
        kurt_daily = 0.0

    print("\n" + "=" * 80)
    print("STRATEGY BACKTEST PERFORMANCE")
    print("=" * 80)
    print(f"Total trades:     {total_trades:,}")
    print(f"Total P&L:       ₹{total_pnl:,.2f}")
    print(f"Win rate:        {win_rate:.2f}%")
    print(f"Avg win:         ₹{avg_win:,.2f}")
    print(f"Avg loss:        ₹{avg_loss:,.2f}")
    total_net_win = winners["pnl_net"].sum()
    total_net_loss = abs(losers["pnl_net"].sum())
    print(f"Profit factor:   {total_net_win / total_net_loss if total_net_loss != 0 else np.inf:.2f}")
    print(f"Sharpe:          {sharpe:.2f} (p-value: {p_value:.4f})")
    print(f"PSR p-value:     {psr_pvalue:.4f}  (skew={skew_daily:.3f}, kurt={kurt_daily:.3f})")
    print(f"Sortino:         {sortino:.2f}")
    print(f"Calmar:          {calmar:.2f}")
    print(f"Max drawdown:    ₹{max_dd:,.2f}")
    print("\nExit reasons:")
    for reason, count in df_all["exit_reason"].value_counts().items():
        print(f"  {reason:25s} {count:5d}")
    return df_all


def save_results_short(trades, daily_stats, vol_df=None, garch_df=None, hmm_df=None):
    if trades:
        df = pd.DataFrame([t.to_dict() for t in trades])
        if vol_df is not None and "date" in vol_df.columns:
            df["entry_date_norm"] = pd.to_datetime(df["entry_date"]).dt.normalize()
            vol_df = vol_df.copy()
            vol_df["date_norm"] = pd.to_datetime(vol_df["date"]).dt.normalize()
            cols = ["date_norm"]
            for c in ["jump_flag", "rv_tercile", "rv_early"]:
                if c in vol_df.columns:
                    cols.append(c)
            if len(cols) > 1:
                df = df.merge(vol_df[cols], left_on="entry_date_norm", right_on="date_norm", how="left")
                df = df.drop(columns=["entry_date_norm", "date_norm"], errors="ignore")
        # GARCH metadata (if not already attached via new_pos attributes)
        if garch_df is not None and "entry_date" in df.columns:
            df["entry_date_n"] = pd.to_datetime(df["entry_date"]).dt.normalize()
            garch_df = garch_df.copy()
            garch_df["date_n"] = pd.to_datetime(garch_df["date"]).dt.normalize()
            gcols = [c for c in ["cond_vol_garch", "cond_vol_egarch"] if c in garch_df.columns]
            if gcols:
                df = df.merge(garch_df[["date_n"] + gcols], left_on="entry_date_n", right_on="date_n", how="left")
                df = df.drop(columns=["entry_date_n", "date_n"], errors="ignore")
        # HMM metadata
        if hmm_df is not None and "entry_date" in df.columns:
            df["entry_date_n"] = pd.to_datetime(df["entry_date"]).dt.normalize()
            hmm_df = hmm_df.copy()
            hmm_df["date_n"] = pd.to_datetime(hmm_df["date"]).dt.normalize()
            hcols = [c for c in ["regime", "regime_prob_low", "regime_prob_mid", "regime_prob_high"] if c in hmm_df.columns]
            if hcols:
                df = df.merge(hmm_df[["date_n"] + hcols], left_on="entry_date_n", right_on="date_n", how="left")
                df = df.rename(columns={"regime": "hmm_regime_daily"})
                df = df.drop(columns=["entry_date_n", "date_n"], errors="ignore")
        out = trades_short_parquet()
        df.to_parquet(out, index=False)
        print(f"✓ Trades: {out}")
        manual_dir().mkdir(parents=True, exist_ok=True)
        df.to_csv(manual_dir() / f"{UNDERLYING}_trades_short.csv", index=False)
    if daily_stats:
        daily_df = pd.DataFrame(daily_stats)
        out = daily_returns_short_parquet()
        daily_df.to_parquet(out, index=False)
        print(f"✓ Daily:  {out}")
        daily_df.to_csv(manual_dir() / f"{UNDERLYING}_daily_returns_short.csv", index=False)


def main():
    print("\n" + "=" * 80)
    print("STARTING BACKTEST")
    print("=" * 80)
    
    print("Loading all shared data tables...")
    data = load_all_shared_data(PARAMS)
    
    # Extract for local readability
    df          = data["df"]
    research_df = data["research_df"]
    iv_lookup   = data["iv_lookup"]
    vol_df      = data["vol_df"]
    garch_df    = data["garch_df"]
    har_df      = data["har_df"]
    hmm_df      = data["hmm_df"]
    var_swap_df = data["var_swap_df"]
    svi_df      = data["svi_df"]
    vol_skew_df = data["vol_skew_df"]

    trades, daily_stats = run_backtest_short(
        df, PARAMS, research_df, iv_lookup=iv_lookup, vol_df=vol_df,
        garch_df=garch_df, har_df=har_df, hmm_df=hmm_df, var_swap_df=var_swap_df,
        svi_df=svi_df, vol_skew_df=vol_skew_df,
    )
    if trades:
        analyze_performance_short(trades, daily_stats)
        save_results_short(trades, daily_stats, vol_df=vol_df,
                           garch_df=garch_df, hmm_df=hmm_df)
    else:
        print("\nNo trades executed. Check filters and data.")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
