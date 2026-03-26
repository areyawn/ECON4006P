"""
SCRIPT A5: BUILD VRP PAIRS (NO CONVERGENCE)

- Reads {UNDERLYING}_intraday_research.parquet
- For each (datetime, expiry_date), identifies AT-THE-MONEY straddles and symmetric strangles
- No premium convergence filtering is applied
- Computes pair-level Greeks
- Saves {UNDERLYING}_intraday_pairs_no_convergence.parquet
"""

from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np

# ====================== CONFIG ======================

from _config import (
    UNDERLYING,
    research_dir,
    straddle_dir,
    research_parquet,
    pairs_no_convergence_parquet,
)

RESEARCH_DIR = research_dir()
STRADDLE_DIR = straddle_dir()
RESEARCH_PARQUET = research_parquet()
PAIRS_PARQUET = pairs_no_convergence_parquet()

RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
STRADDLE_DIR.mkdir(parents=True, exist_ok=True)

# strike grid and offset
STRIKE_STEP = {"NIFTY": 50, "BANKNIFTY": 100, "FINNIFTY": 50}.get(UNDERLYING, 50)
MAX_OFFSET_STEPS = 6

def log(msg: str) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {msg}")

# ====================== MAIN PROCESS ======================

def build_pairs_for_group(grp: pd.DataFrame) -> pd.DataFrame:
    """
    Build pairs (straddles + symmetric strangles) for a single
    (datetime, expiry_date) group. No premium tolerance check.
    """
    required = {"right", "strike_price", "close", "open", "high", "low", "delta", "gamma", "vega", "theta", "underlying_close", "iv"}
    if not required.issubset(grp.columns):
        return pd.DataFrame()

    # Underlying and ATM
    S = grp["underlying_close"].iloc[0]
    atm_strike = (S / STRIKE_STEP).round() * STRIKE_STEP

    # Split calls and puts (case-insensitive)
    calls = grp[grp["right"].str.upper() == "CALL"].copy()
    puts  = grp[grp["right"].str.upper() == "PUT"].copy()

    if calls.empty or puts.empty:
        return pd.DataFrame()

    leg_cols = ["strike_price", "close", "open", "high", "low", "volume", "open_interest", "iv", "delta", "gamma", "vega", "theta"]
    if "dte_trading" in grp.columns:
        leg_cols = leg_cols + ["dte_trading"]

    calls = calls[leg_cols + ["underlying_close"]].rename(columns={
        "strike_price": "K_call",
        "close":        "price_call",
        "open":         "open_call",
        "high":         "high_call",
        "low":          "low_call",
        "volume":       "volume_call",
        "open_interest":"open_interest_call",
        "iv":           "iv_call",
        "delta":        "delta_call",
        "gamma":        "gamma_call",
        "vega":         "vega_call",
        "theta":        "theta_call",
        "dte_trading":  "dte_trading_call",
    })

    puts = puts[leg_cols + ["underlying_close"]].rename(columns={
        "strike_price": "K_put",
        "close":        "price_put",
        "open":         "open_put",
        "high":         "high_put",
        "low":          "low_put",
        "volume":       "volume_put",
        "open_interest":"open_interest_put",
        "iv":           "iv_put",
        "delta":        "delta_put",
        "gamma":        "gamma_put",
        "vega":         "vega_put",
        "theta":        "theta_put",
        "dte_trading":  "dte_trading_put",
    })

    pairs = []

    # --- 1) Straddles: K_call = K_put near ATM ---
    merged_straddle = pd.merge(
        calls,
        puts,
        left_on=["K_call", "underlying_close"],
        right_on=["K_put", "underlying_close"],
        how="inner",
    )

    if not merged_straddle.empty:
        merged_straddle["pair_type"] = "straddle"
        merged_straddle["width_pts"] = merged_straddle["K_call"] - merged_straddle["K_put"]
        merged_straddle["atm_strike"] = atm_strike
        merged_straddle["moneyness_call_pts"] = merged_straddle["K_call"] - atm_strike
        merged_straddle["moneyness_put_pts"] = merged_straddle["K_put"] - atm_strike
        pairs.append(merged_straddle)

    # --- 2) Symmetric strangles ---
    call_strikes = sorted(calls["K_call"].unique())
    put_strikes  = sorted(puts["K_put"].unique())

    for n in range(1, MAX_OFFSET_STEPS + 1):
        Kc = atm_strike + n * STRIKE_STEP
        Kp = atm_strike - n * STRIKE_STEP

        if (Kc in call_strikes) and (Kp in put_strikes):
            c_leg = calls[calls["K_call"] == Kc]
            p_leg = puts[puts["K_put"] == Kp]

            if c_leg.empty or p_leg.empty:
                continue

            merged_strangle = c_leg.assign(key=1).merge(
                p_leg.assign(key=1), on=["key", "underlying_close"], suffixes=("_c", "_p")
            ).drop(columns=["key"])

            if merged_strangle.empty:
                continue

            merged_strangle["pair_type"] = "strangle"
            merged_strangle["width_pts"] = merged_strangle["K_call"] - merged_strangle["K_put"]
            merged_strangle["atm_strike"] = atm_strike
            merged_strangle["moneyness_call_pts"] = merged_strangle["K_call"] - atm_strike
            merged_strangle["moneyness_put_pts"] = merged_strangle["K_put"] - atm_strike

            pairs.append(merged_strangle)

    if not pairs:
        return pd.DataFrame()

    all_pairs = pd.concat(pairs, ignore_index=True)

    # Calculate pair mean IV
    all_pairs["mean_iv"] = (all_pairs["iv_call"] + all_pairs["iv_put"]) / 2.0
    
    # Legacy diagnostic: premium asymmetry between legs. Not used as a filter in the VRP framework.
    all_pairs["V_open"] = all_pairs["open_call"] + all_pairs["open_put"]
    all_pairs["premium_rel_diff"] = np.where(
        all_pairs["V_open"] > 0,
        np.abs(all_pairs["open_call"] - all_pairs["open_put"]) / (0.5 * all_pairs["V_open"]),
        np.nan,
    )

    all_pairs["delta_pair"] = all_pairs["delta_call"] + all_pairs["delta_put"]
    all_pairs["gamma_pair"] = all_pairs["gamma_call"] + all_pairs["gamma_put"]
    all_pairs["vega_pair"]  = all_pairs["vega_call"]  + all_pairs["vega_put"]
    all_pairs["theta_pair"] = all_pairs["theta_call"] + all_pairs["theta_put"]

    return all_pairs


def main():
    log(f"=== {UNDERLYING}: BUILD VRP PAIRS ===")

    log(f"Loading research data from {RESEARCH_PARQUET}")
    df = pd.read_parquet(RESEARCH_PARQUET)

    if "underlying" in df.columns:
        df = df[df["underlying"] == UNDERLYING].copy()

    for col in ["datetime", "date", "time", "expiry_date"]:
        if col not in df.columns:
            log(f"ERROR: Research table missing '{col}' column.")
            raise SystemExit(1)

    log("Sorting and getting unique dates...")
    df = df.sort_values(["date", "time", "expiry_date", "datetime"]).reset_index(drop=True)
    unique_dates = df["date"].unique()
    log(f"Found {len(unique_dates)} unique trading days.")

    all_pairs_list = []

    for d in unique_dates:
        # log(f"Processing date: {d}")
        df_day = df[df["date"] == d].copy()

        group_keys_day = ["datetime", "expiry_date", "date", "time"]
        for (dt, exp, date_val, time_val), grp in df_day.groupby(group_keys_day):
            out = build_pairs_for_group(grp)
            if not out.empty:
                out["datetime"] = dt
                out["date"] = date_val
                out["time"] = time_val
                out["expiry_date"] = exp
                out["underlying"] = UNDERLYING
                all_pairs_list.append(out)

    if not all_pairs_list:
        log("WARNING: No pairs found in entire sample.")
        all_pairs = pd.DataFrame()
    else:
        all_pairs = pd.concat(all_pairs_list, ignore_index=True)
        log(f"Total VRP pairs (straddle + strangle): {len(all_pairs):,}")

        all_pairs = all_pairs.sort_values(
            ["date", "time", "expiry_date", "pair_type", "K_put", "K_call"]
        ).reset_index(drop=True)

    log(f"Saving pairs to:\n  {PAIRS_PARQUET}")
    all_pairs.to_parquet(PAIRS_PARQUET)

    log("=== SCRIPT A5 COMPLETE ===")


if __name__ == "__main__":
    main()
