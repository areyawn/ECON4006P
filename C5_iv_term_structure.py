"""
IV Term Structure Slope
========================
For each trading day, computes the implied volatility term structure slope
between the nearest and next-nearest expiry ATM options:

    term_structure_slope = iv_near - iv_next

Backwardation (negative slope) → near-term IV elevated → crash risk premium
→ unfavourable for short straddles.

Contango (positive slope) → normal term structure → mean-reversion regime
→ favourable for short straddles.

Output: {UNDERLYING}_iv_term_structure.parquet with columns:
    date, iv_near, iv_next, term_structure_slope

Uses the 09:15–10:00 morning window (pre-entry, eliminates lookahead).
Follows C3_svi_surface_fit.py structure.

Reference: Carr & Wu (2009), Todorov (2010)

Usage:
    python C5_iv_term_structure.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import time as dt_time
from _config import (
    research_parquet,
    research_dir,
    UNDERLYING,
)


def build_iv_term_structure(research_path=None):
    """Compute daily IV term structure slope.

    For each trading day:
    1. Filter to the 09:15–10:00 morning window
    2. Identify the two nearest expiries
    3. Compute median ATM IV for each expiry
    4. term_structure_slope = iv_near - iv_next
    5. Handle 0-DTE edge case: use 1-DTE as iv_near

    Returns a DataFrame with columns [date, iv_near, iv_next, term_structure_slope].
    """
    if research_path is None:
        research_path = research_parquet()

    print("Loading research data for IV term structure...", flush=True)
    df = pd.read_parquet(str(research_path))
    df["date"] = pd.to_datetime(df["date"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["expiry_date"] = pd.to_datetime(df["expiry_date"])

    # Filter to valid IV
    df = df.dropna(subset=["iv", "strike_price", "atm_strike"])
    df = df[df["iv"] > 0.01]

    # Use the morning pre-entry window (09:15-10:00) — no lookahead
    df = df[
        (df["datetime"].dt.time >= dt_time(9, 15)) &
        (df["datetime"].dt.time <= dt_time(10, 0))
    ]
    df["date_only"] = df["date"].dt.date

    results = []
    unique_dates = sorted(df["date_only"].unique())
    total = len(unique_dates)

    for idx, d in enumerate(unique_dates):
        if idx % 100 == 0:
            print(f"  Term structure: {idx}/{total} days...", flush=True)

        day_data = df[df["date_only"] == d]
        if len(day_data) == 0:
            continue

        # Get all uniqey expiries, normalise timestampt to avoid date vs timestampt comparison failures in chain filtering (bug fix).
        expiries = sorted(
            pd.Timestamp(e).normalize() for e in day_data["expiry_date"].unique()
        )    

        if len(expiries) < 2:
            results.append({
                "date": d, "iv_near": np.nan, "iv_next": np.nan,
                "term_structure_slope": np.nan,
            })
            continue

        current_date_ts = pd.Timestamp(d).normalize()
        dte_nearest =(expiries[0] - current_date_ts).days

        # 0-DTE edge case: gamma explosion on expiry day skip to next pair
        if dte_nearest <= 0 and len(expiries) >= 3:
            near_exp = expiries[1]
            next_exp = expiries[2]
        elif dte_nearest <= 0 and len(expiries) == 2:
            near_exp = expiries[1]
            next_exp = None  # cannot compute slope
        else:
            near_exp = expiries[0]
            next_exp = expiries[1]

        if next_exp is None:
            results.append({
                "date": d, "iv_near": np.nan, "iv_next": np.nan,
                "term_structure_slope": np.nan,
            })
            continue

        # Get ATM strike for the day
        atm_strike = day_data["atm_strike"].iloc[0]

        # use dt.normalise() on both sides , fixes the timestamp/date mismatch
        near_chain = day_data[day_data["expiry_date"].dt.normalize() == near_exp]
        iv_near = _get_atm_iv(near_chain, atm_strike)

        next_chain = day_data[day_data["expiry_date"].dt.normalize() == next_exp]
        iv_next = _get_atm_iv(next_chain, atm_strike)

        # Compute slope
        if pd.notna(iv_near) and pd.notna(iv_next):
            slope = iv_near - iv_next
        else:
            slope = np.nan

        results.append({
            "date": d,
            "iv_near": iv_near,
            "iv_next": iv_next,
            "term_structure_slope": slope,
        })

    out = pd.DataFrame(results)
    out["date"] = pd.to_datetime(out["date"])

    # Save
    out_path = research_dir() / f"{UNDERLYING}_iv_term_structure.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)

    csv_path = out_path.with_suffix(".csv")
    out.to_csv(csv_path, index=False)

    # Summary
    valid = out["term_structure_slope"].dropna()
    print(f"\n{'='*60}")
    print(f"IV Term Structure Summary ({UNDERLYING})")
    print(f"{'='*60}")
    print(f"  Days computed:   {len(valid)} / {total}")
    print(f"  Mean slope:      {valid.mean():.6f}")
    print(f"  Median slope:    {valid.median():.6f}")
    print(f"  Std:             {valid.std():.6f}")
    print(f"  % Backwardation: {(valid < 0).mean()*100:.1f}%")
    print(f"  % Contango:      {(valid > 0).mean()*100:.1f}%")
    print(f"\n  Saved: {out_path}")
    print(f"  CSV:   {csv_path}")

    return out


def _get_atm_iv(chain, atm_strike):
    """Get median ATM IV from an option chain for a given ATM strike.

    Uses the closest 3 strikes to ATM to get a robust median IV estimate.
    Averages across the latest snapshot in the morning window.
    """
    if chain.empty:
        return np.nan

    # Use the latest snapshot in the window
    latest_time = chain["datetime"].max()
    snapshot = chain[chain["datetime"] == latest_time]

    if snapshot.empty:
        return np.nan

    # Find strikes closest to ATM (within 3 strikes)
    snapshot = snapshot.copy()
    snapshot["dist_to_atm"] = (snapshot["strike_price"] - atm_strike).abs()
    nearest = snapshot.nsmallest(6, "dist_to_atm")  # top 6 rows (3 strikes × CE/PE)

    if nearest.empty:
        return np.nan

    return nearest["iv"].median()


if __name__ == "__main__":
    build_iv_term_structure()
