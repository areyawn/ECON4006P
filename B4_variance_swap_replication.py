"""
Model-Free Variance Swap Replication — Phase 2 Upgrade.

Implements the Demeterfi et al. (1999) / Britten-Jones & Neuberger (2000) formula:

    K_var = (2·e^{rT}/T) · Σ_i  [ΔK_i / K_i²] · Price_OTM(K_i)

where OTM options are puts below F (forward) and calls above F.

This removes the Black-Scholes model dependency and defines VRP in a no-arbitrage
framework. The resulting K_var (implied variance strike) is the price of a
variance swap and is our fundamental measure of implied variance.

Output: {UNDERLYING}_variance_swap_strikes.parquet with columns:
    date, expiry_date, T_years, K_var, n_strikes_used, forward_price
"""
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import time as dt_time


from _config import RISK_FREE_RATE, DIVIDEND_YIELD
RISK_FREE = RISK_FREE_RATE


def forward_price(spot: float, r: float, T: float, q: float = DIVIDEND_YIELD) -> float:
    """Forward price F = S · e^{(r-q)T} for dividend-paying index."""
    return spot * np.exp((r - q) * T)


def replicate_variance_strike(
    strikes: np.ndarray,
    option_prices: np.ndarray,
    rights: np.ndarray,          # array of 'CALL' or 'PUT' (upper-case)
    spot: float,
    T: float,
    r: float = RISK_FREE,
    min_strikes: int = 3,
) -> dict:
    """
    Compute the model-free variance strike K_var for a single (datetime, expiry) snapshot.

    Parameters
    ----------
    strikes       : array of strike prices
    option_prices : array of corresponding mid-prices (OTM only)
    rights        : array of 'CALL' or 'PUT'
    spot          : underlying spot price at this snapshot
    T             : time-to-expiry in years
    r             : risk-free rate (annual)
    min_strikes   : minimum OTM options required to compute K_var

    Returns
    -------
    dict with K_var, n_strikes_used, forward_price
    """
    if T <= 0 or spot <= 0:
        return {"K_var": np.nan, "n_strikes_used": 0, "forward_price": np.nan}

    F = forward_price(spot, r, T)
    df_factor = np.exp(r * T)

    # Use OTM: puts where K < F, calls where K > F; at-the-money split by convention
    rows = []
    for K, price, right in zip(strikes, option_prices, rights):
        if price <= 0 or np.isnan(price):
            continue
        right_upper = str(right).upper()
        if right_upper == "PUT" and K <= F:
            rows.append((K, price))
        elif right_upper == "CALL" and K >= F:
            rows.append((K, price))

    if len(rows) < min_strikes:
        return {"K_var": np.nan, "n_strikes_used": len(rows), "forward_price": F}

    rows_sorted = sorted(rows, key=lambda x: x[0])
    K_arr = np.array([r[0] for r in rows_sorted])
    P_arr = np.array([r[1] for r in rows_sorted])

    # Trapezoidal ΔK for each strike (half-spacing at edges)
    n = len(K_arr)
    dK = np.empty(n)
    if n == 1:
        dK[0] = K_arr[0]  # degenerate
    else:
        dK[0]  = K_arr[1] - K_arr[0]
        dK[-1] = K_arr[-1] - K_arr[-2]
        dK[1:-1] = (K_arr[2:] - K_arr[:-2]) / 2.0

    # Variance swap integral: Σ (dK / K²) · Price_OTM · e^{rT}
    integral = np.nansum((dK / K_arr ** 2) * P_arr)
    K_var = (2.0 * df_factor / T) * integral

    return {
        "K_var": float(K_var),
        "n_strikes_used": n,
        "forward_price": float(F),
    }


def build_variance_swap_table(
    research_parquet_path: Path,
    output_parquet_path: Path,
    r: float = RISK_FREE,
    min_strikes: int = 3,
    time_col: str = "datetime",
) -> pd.DataFrame:
    """
    Compute K_var per (date, expiry_date) from the research panel.

    Uses the OTM option cross-section at each *date* (aggregate across intraday
    timestamps by taking the mean price per strike per day — reduces noise).

    Output columns: date, expiry_date, T_years, K_var, n_strikes_used, forward_price
    """
    df = pd.read_parquet(research_parquet_path)
    required = {"date", "expiry_date", "strike_price", "close", "right", "underlying_close", "days_to_expiry"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Research parquet missing columns: {missing}")

    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.normalize()
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["underlying_close"] = pd.to_numeric(df["underlying_close"], errors="coerce")
    df["days_to_expiry"] = pd.to_numeric(df["days_to_expiry"], errors="coerce")
    df = df.dropna(subset=["close", "underlying_close", "days_to_expiry", "strike_price"])
    df = df[df["close"] > 0]

    # Restrict to morning pre-entry window (09:15–09:59) to eliminate lookahead
    # contamination. K_var must only use pricing data available before the
    # strategy's earliest entry time (10:00 AM).
    df["datetime"] = pd.to_datetime(df[time_col])
    df["time_only"] = df["datetime"].dt.time
    snapshot_df = df[
        (df["time_only"] >= dt_time(9, 15)) &
        (df["time_only"] <= dt_time(9, 59))
    ].copy()
    if len(snapshot_df) == 0:
        print("WARNING: No data in 09:15-09:59 window. K_var will be empty.")
        return pd.DataFrame(columns=["date", "expiry_date", "T_years", "K_var", "n_strikes_used", "forward_price"])

    # Aggregate to daily level per (date, expiry_date, strike_price, right)
    agg = (
        snapshot_df.groupby(["date", "expiry_date", "strike_price", "right"])
        .agg(
            price_mean=("close", "mean"),
            spot_mean=("underlying_close", "mean"),
            dte_mean=("days_to_expiry", "mean"),
        )
        .reset_index()
    )
    agg["T_years"] = agg["dte_mean"] / 365.0

    rows = []
    for (d, exp), grp in agg.groupby(["date", "expiry_date"]):
        T = grp["T_years"].mean()
        spot = grp["spot_mean"].mean()
        result = replicate_variance_strike(
            strikes=grp["strike_price"].values,
            option_prices=grp["price_mean"].values,
            rights=grp["right"].values,
            spot=spot,
            T=T,
            r=r,
            min_strikes=min_strikes,
        )
        rows.append({
            "date": d,
            "expiry_date": exp,
            "T_years": T,
            "K_var": result["K_var"],
            "n_strikes_used": result["n_strikes_used"],
            "forward_price": result["forward_price"],
        })

    out = pd.DataFrame(rows).sort_values(["date", "expiry_date"]).reset_index(drop=True)
    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_parquet_path, index=False)
    return out


def main():
    """Replicate variance swap strikes for configured underlying."""
    from _config import research_parquet, variance_swap_parquet, manual_dir, UNDERLYING

    rp = research_parquet()
    out_path = variance_swap_parquet()
    if not rp.exists():
        print(f"Research parquet not found: {rp}. Run A3_compute_greeks_iv.py first.")
        return
    print(f"Replicating model-free variance swap strikes for {UNDERLYING}...")
    out = build_variance_swap_table(rp, out_path)
    valid = out["K_var"].notna().sum()
    total = len(out)
    print(f"  Records: {total}  |  Valid K_var: {valid} ({100*valid/max(total,1):.1f}%)")
    print(f"  Mean K_var: {out['K_var'].mean():.6f}  |  Median: {out['K_var'].median():.6f}")
    csv_path = manual_dir() / f"{UNDERLYING}_variance_swap_strikes.csv"
    manual_dir().mkdir(parents=True, exist_ok=True)
    out.to_csv(csv_path, index=False)
    print(f"  Saved: {out_path}")
    print(f"  CSV:   {csv_path}")


if __name__ == "__main__":
    main()
