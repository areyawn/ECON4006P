"""
Dealer Gamma Exposure Proxy
=============================
Computes a simplified net gamma exposure (GEX) proxy for each trading day:

    GEX_proxy = Σ(OI_call × gamma_call - OI_put × gamma_put) × lot_size

Positive GEX → dealers net long gamma → dampen moves → mean-reversion
→ favourable for short straddles.

Negative GEX → dealers net short gamma → amplify moves → trending
→ unfavourable for short straddles.

**Limitation:** The dealer-direction assumption (dealers are short the
options retail buys) introduces systematic uncertainty without
transaction-level data. This is built as a DIAGNOSTIC tool first.
Do not use as a hard entry filter until validated via regressions.

Output: {UNDERLYING}_dealer_gamma.parquet with columns:
    date, gex_proxy, gex_call_component, gex_put_component

Uses the 09:15–10:00 morning window for consistency with C3/C5.

Usage:
    python C6_dealer_gamma.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import time as dt_time
from _config import (
    research_parquet,
    research_dir,
    UNDERLYING,
    get_lot_size,
)


def build_dealer_gamma_proxy(research_path=None):
    """Compute daily dealer gamma proxy.

    For each trading day:
    1. Filter to the 09:15–10:00 morning window
    2. Use the nearest expiry chain (most liquid)
    3. Compute GEX_proxy = Σ(OI_call × gamma_call) - Σ(OI_put × gamma_put)
    4. Scale by lot size

    Returns a DataFrame with columns [date, gex_proxy, gex_call_component, gex_put_component].
    """
    if research_path is None:
        research_path = research_parquet()

    print("Loading research data for dealer gamma proxy...", flush=True)
    df = pd.read_parquet(str(research_path))
    df["date"] = pd.to_datetime(df["date"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["expiry_date"] = pd.to_datetime(df["expiry_date"])

    # Need gamma and open_interest columns
    required_cols = {"gamma", "open_interest", "strike_price"}
    # Accept either "right" or "option_type" as the option direction column
    _right_col = None
    for _candidate in ["right", "option_type"]:
        if _candidate in df.columns:
            _right_col = _candidate
            break
    if _right_col is None:
        required_cols.add("option_type")  # force failure with helpful error
    if not required_cols.issubset(set(df.columns)) or _right_col is None:
        missing = (required_cols - set(df.columns))
        if _right_col is None:
            missing.add("right / option_type")
        print(f"  WARNING: Missing columns {missing}. Cannot compute GEX proxy.")
        # Create an empty output
        out = pd.DataFrame(columns=["date", "gex_proxy", "gex_call_component", "gex_put_component"])
        out_path = research_dir() / f"{UNDERLYING}_dealer_gamma.parquet"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(out_path, index=False)
        print(f"  Saved empty placeholder: {out_path}")
        return out

    # Filter to valid data
    df = df.dropna(subset=["gamma", "open_interest"])
    df = df[df["gamma"] > 0]
    df = df[df["open_interest"] > 0]

    # Morning pre-entry window
    df = df[
        (df["datetime"].dt.time >= dt_time(9, 15)) &
        (df["datetime"].dt.time <= dt_time(10, 0))
    ]
    df["date_only"] = df["date"].dt.date

    lot_size = get_lot_size(UNDERLYING)

    results = []
    unique_dates = sorted(df["date_only"].unique())
    total = len(unique_dates)

    for idx, d in enumerate(unique_dates):
        if idx % 100 == 0:
            print(f"  Dealer gamma: {idx}/{total} days...", flush=True)

        day_data = df[df["date_only"] == d]
        if len(day_data) == 0:
            continue

        # Use nearest expiry (most liquid)
        nearest_exp = day_data["expiry_date"].min()
        chain = day_data[day_data["expiry_date"] == nearest_exp]

        # Use the latest snapshot in the window
        latest_time = chain["datetime"].max()
        snapshot = chain[chain["datetime"] == latest_time]

        # Separate calls and puts
        # Normalise option_type to handle various spellings (CE/PE, Call/Put, CALL/PUT)
        snapshot = snapshot.copy()
        snapshot["_otype"] = snapshot[_right_col].str.upper().str.strip()

        calls = snapshot[snapshot["_otype"].isin(["CE", "CALL"])]
        puts = snapshot[snapshot["_otype"].isin(["PE", "PUT"])]

        # GEX components
        gex_call = (calls["open_interest"] * calls["gamma"]).sum() * lot_size
        gex_put = (puts["open_interest"] * puts["gamma"]).sum() * lot_size

        # Net GEX (dealers assumed short options: long gamma on calls, short gamma on puts)
        gex_proxy = gex_call - gex_put

        results.append({
            "date": d,
            "gex_proxy": gex_proxy,
            "gex_call_component": gex_call,
            "gex_put_component": gex_put,
        })

    out = pd.DataFrame(results)
    out["date"] = pd.to_datetime(out["date"])

    # Save
    out_path = research_dir() / f"{UNDERLYING}_dealer_gamma.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)

    csv_path = out_path.with_suffix(".csv")
    out.to_csv(csv_path, index=False)

    # Summary
    valid = out["gex_proxy"].dropna()
    print(f"\n{'='*60}")
    print(f"Dealer Gamma Exposure Proxy Summary ({UNDERLYING})")
    print(f"{'='*60}")
    print(f"  Days computed:       {len(valid)} / {total}")
    print(f"  Mean GEX proxy:      {valid.mean():,.0f}")
    print(f"  Median GEX proxy:    {valid.median():,.0f}")
    print(f"  Std:                 {valid.std():,.0f}")
    print(f"  % Positive (long γ): {(valid > 0).mean()*100:.1f}%")
    print(f"  % Negative (short γ):{(valid < 0).mean()*100:.1f}%")
    print(f"\n  Saved: {out_path}")
    print(f"  CSV:   {csv_path}")

    return out


if __name__ == "__main__":
    build_dealer_gamma_proxy()
