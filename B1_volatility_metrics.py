"""
Volatility metrics: Realised variance (RV), Bipower variation (BPV), jump detection,
forward-matched RV, and IV surface skew slope.
Phase 1 upgrade: compute_forward_rv() aligns RV horizon with IV horizon per trade.
Phase 4 upgrade: compute_iv_skew_slope() measures smile slope for skew VRP.
Uses spot (underlying_close) from research/panel; outputs daily and optional intraday vol table.
Jump detection per Dr. Zou: RV - BPV identifies jump component; flag when (RV - BPV) or RV/BPV exceeds threshold.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

# Bipower constant: mu_1 = E|Z| = sqrt(2/pi) for Z ~ N(0,1)
MU1 = np.sqrt(2 / np.pi)


def log_returns(prices: np.ndarray) -> np.ndarray:
    """Log returns from price series; length n-1."""
    p = np.asarray(prices, dtype=float)
    return np.diff(np.log(p + 1e-12))


def realised_variance(returns: np.ndarray) -> float:
    """Realised variance = sum of squared returns."""
    r = np.asarray(returns, dtype=float)
    return np.nansum(r ** 2)


def bipower_variation(returns: np.ndarray) -> float:
    """Bipower variation = (pi/2) * sum |r_t| * |r_{t-1}| (jump-robust)."""
    r = np.asarray(returns, dtype=float)
    n = len(r)
    if n < 2:
        return 0.0
    return (np.pi / 2) * np.nansum(np.abs(r[1:]) * np.abs(r[:-1]))


def compute_daily_rv_bpv(
    spot_df: pd.DataFrame,
    datetime_col: str = "datetime",
    price_col: str = "underlying_close",
    date_col: str = "date",
) -> pd.DataFrame:
    """
    Compute per-day RV and BPV from spot series.
    spot_df: DataFrame with datetime_col, price_col, date_col (one row per bar or duplicate dates ok).
    Returns DataFrame with date, rv, bpv, rv_minus_bpv.
    RV and BPV are ANNUALIZED: raw_sum_of_squares * 252.
    Correct formula: daily variance = sum(r_t²), annualised = sum(r_t²) * 252.
    Do NOT multiply by bars_per_day — this inflates by ~375x.
    This puts them in the same units as IV² (annualized variance), enabling
    unit-consistent comparisons (e.g. HAR-RV filter: IV² > har_forecast).
    """
    spot_df = spot_df[[datetime_col, price_col, date_col]].copy()
    spot_df = spot_df.sort_values(datetime_col).reset_index(drop=True)
    spot_df["_log_ret"] = np.log(spot_df[price_col].astype(float) + 1e-12).diff()

    # Compute median bars/day for annualization factor
    bars_per_day_series = spot_df.groupby(date_col)[datetime_col].count()
    bars_per_day = int(bars_per_day_series.median()) if len(bars_per_day_series) > 0 else 375

    daily = []
    for d, grp in spot_df.groupby(date_col):
        grp = grp.sort_values(datetime_col).copy()
        
        # --- 1) Unfiltered RV for HMM (rv_raw_uncapped) ---
        # This is strictly the pre-gap-filter RV calculation, including overnight and intraday gaps.
        ret_unfiltered = grp["_log_ret"].dropna().values
        if len(ret_unfiltered) < 2:
            rv_uncapped = np.nan
        else:
            rv_uncapped = realised_variance(ret_unfiltered) * 252
            
        # --- 2) Filtered RV for HAR (rv) ---
        # Within-day gap filter: nullify returns spanning gaps > 5 min
        grp["_gap_min"] = grp[datetime_col].diff().dt.total_seconds() / 60
        grp["_log_ret_clean"] = grp["_log_ret"].where(grp["_gap_min"] <= 5, np.nan)
        ret_clean = grp["_log_ret_clean"].dropna().values
            

        # 1) The strict series for HAR (null if < 300 bars)
        from _config import UNDERLYING as _ul
        _min_bars = 300 if _ul == "BANKNIFTY" else 100
        if len(grp) < _min_bars or len(ret_clean) < 2:
            rv_har = np.nan
            bpv_har = np.nan
        else:
            rv_har = realised_variance(ret_clean) * 252  # same numeric value, just strict inclusion
            bpv_har = bipower_variation(ret_clean) * 252

        daily.append({
            "date": d, 
            "rv": rv_har, 
            "bpv": bpv_har, 
            "rv_minus_bpv": rv_har - bpv_har if not np.isnan(rv_har) and bpv_har > 0 else np.nan,
            "rv_raw_uncapped": rv_uncapped  # Keep value for HMM even if < 300 bars
        })
    out = pd.DataFrame(daily)
    return out


def add_jump_flag(
    daily_df: pd.DataFrame,
    rv_minus_bpv_col: str = "rv_minus_bpv",
    threshold_quantile: float = 0.95,
    ratio_threshold: float = None,
) -> pd.DataFrame:
    """
    Add jump_flag: 1 when (RV - BPV) > threshold (e.g. 95th percentile) or when RV/BPV > ratio_threshold.
    """
    df = daily_df.copy()
    valid = df[rv_minus_bpv_col].notna() & (df["bpv"] > 0)
    if valid.sum() == 0:
        df["jump_flag"] = 0
        return df
    q = df.loc[valid, rv_minus_bpv_col].quantile(threshold_quantile)
    df["jump_flag"] = 0
    df.loc[valid & (df[rv_minus_bpv_col] >= q), "jump_flag"] = 1
    if ratio_threshold is not None:
        ratio = df["rv"] / df["bpv"].replace(0, np.nan)
        df.loc[ratio > ratio_threshold, "jump_flag"] = 1
    return df


def add_rv_terciles(df, rv_col="rv", min_obs: int = 63):
    """
    Assign RV tercile (0=low, 1=mid, 2=high) using an expanding window.
    Tercile for day T is computed using only RV observations up to day T-1.
    No look-ahead bias. First min_obs days receive NaN.
    """
    rv_vals = df[rv_col].values.astype(float)
    n = len(rv_vals)
    terciles = np.full(n, np.nan)

    for i in range(min_obs, n):
        if np.isnan(rv_vals[i]):
            continue
        history = rv_vals[:i]
        valid_hist = history[~np.isnan(history)]
        if len(valid_hist) < min_obs:
            continue
        p33 = np.percentile(valid_hist, 33.33)
        p67 = np.percentile(valid_hist, 66.67)
        if rv_vals[i] <= p33:
            terciles[i] = 0.0
        elif rv_vals[i] <= p67:
            terciles[i] = 1.0
        else:
            terciles[i] = 2.0

    df["rv_tercile"] = terciles
    return df


def compute_early_rv(
    spot_df: pd.DataFrame,
    datetime_col: str = "datetime",
    price_col: str = "underlying_close",
    date_col: str = "date",
    first_n_bars: int = 45,
) -> pd.DataFrame:
    """
    Per-day RV using only first first_n_bars bars of the day (e.g. 45 = first 45 minutes).
    Returns DataFrame with date, rv_early.
    """
    spot_df = spot_df[[datetime_col, price_col, date_col]].drop_duplicates(subset=[datetime_col])
    spot_df = spot_df.sort_values(datetime_col).reset_index(drop=True)

    daily = []
    for d, grp in spot_df.groupby(date_col):
        grp = grp.sort_values(datetime_col).head(first_n_bars + 1)
        if len(grp) < 2:
            daily.append({"date": d, "rv_early": np.nan})
            continue
        ret = np.diff(np.log(grp[price_col].astype(float).values + 1e-12))
        rv_early = realised_variance(ret)
        daily.append({"date": d, "rv_early": rv_early})
    return pd.DataFrame(daily)


def compute_forward_rv(
    spot_df: pd.DataFrame,
    entry_date,
    expiry_date,
    entry_datetime=None,
    datetime_col: str = "datetime",
    price_col: str = "underlying_close",
    date_col: str = "date",
    annualise: bool = False,
) -> float:
    """
    Compute forward realised variance from entry to expiry.
    This gives horizon-matched RV aligned with the IV horizon per trade.

    VRP_forward = IV_t^2 - RV_forward(t, T)  [work in variance space]

    Parameters
    ----------
    spot_df        : full spot DataFrame with datetime_col, price_col, date_col
    entry_date     : trade entry date (date or Timestamp) — used as fallback
    expiry_date    : expiry date (date or Timestamp)
    entry_datetime : exact entry timestamp — if provided, RV starts here (not day open)
    annualise      : if True, multiply by 252 * median(bars_per_day) / n_bars

    Returns
    -------
    float : forward realised variance (unannualised by default)
    """
    t_end = pd.Timestamp(expiry_date).normalize()

    if entry_datetime is not None:
        # Exact timestamp slice: RV from entry minute to expiry close
        t_start = pd.Timestamp(entry_datetime)
        mask = (
            spot_df[datetime_col] >= t_start
        ) & (
            spot_df[date_col].dt.normalize() <= t_end
        )
    else:
        # Fallback: day-level slice
        t_start = pd.Timestamp(entry_date).normalize()
        mask = (
            spot_df[date_col].dt.normalize() >= t_start
        ) & (
            spot_df[date_col].dt.normalize() <= t_end
        )

    window = spot_df[mask].sort_values(datetime_col)
    if len(window) < 2:
        return np.nan
    log_ret = np.diff(np.log(window[price_col].astype(float).values + 1e-12))
    rv_fwd = float(np.nansum(log_ret ** 2))
    if annualise:
        n_bars = len(log_ret)
        # Compute median bars/day from the window for accurate annualization
        bars_per_day_series = window.groupby(window[date_col].dt.date)[datetime_col].count()
        bars_per_day = int(bars_per_day_series.median()) if len(bars_per_day_series) > 0 else 375
        rv_fwd = rv_fwd * (252 * bars_per_day / max(n_bars, 1))
    return rv_fwd


def compute_iv_skew_slope(
    research_df: pd.DataFrame,
    atm_band_pct: float = 0.10,
    min_strikes: int = 2,
) -> pd.DataFrame:
    """
    Compute daily IV surface skew slope: dIV/d[log(K/F)].

    Uses OTM puts (strikes below ATM) and OTM calls (above ATM) within
    ±atm_band_pct * spot to estimate the slope of the implied vol smile.

    Returns DataFrame with (date, expiry_date, skew_slope).
    """
    required = {"date", "expiry_date", "strike_price", "iv", "underlying_close", "right"}
    if not required.issubset(research_df.columns):
        return pd.DataFrame(columns=["date", "expiry_date", "skew_slope"])

    df = research_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.normalize()
    df["iv"] = pd.to_numeric(df["iv"], errors="coerce")
    df = df.dropna(subset=["iv", "underlying_close", "strike_price"])
    df = df[df["iv"] > 0]

    rows = []
    for (d, exp), grp in df.groupby(["date", "expiry_date"]):
        S = grp["underlying_close"].median()
        if S <= 0:
            continue
        lo, hi = S * (1 - atm_band_pct), S * (1 + atm_band_pct)
        # OTM puts below ATM, OTM calls above ATM
        r_upper = grp["right"].str.upper().str.strip()
        # Volatility skew = (OTM put IV - OTM call IV) / ATM IV
        # Standard practitioner skew metric. Positive = put richness (normal for NSE).
        # Uses near-ATM strikes within atm_band_pct of spot on each side.
        r_upper = grp["right"].str.upper().str.strip()
        puts  = grp[(r_upper.isin(["PUT", "P", "PE"]))  & (grp["strike_price"] >= lo) & (grp["strike_price"] < S)]
        calls = grp[(r_upper.isin(["CALL", "C", "CE"])) & (grp["strike_price"] >  S)  & (grp["strike_price"] <= hi)]
        put_iv  = puts.groupby("strike_price")["iv"].median()
        call_iv = calls.groupby("strike_price")["iv"].median()
        if len(put_iv) < 1 or len(call_iv) < 1:
            rows.append({"date": d, "expiry_date": exp, "skew_slope": np.nan})
            continue
        atm_tight = grp[np.abs(grp["strike_price"] - S) <= S * 0.01]["iv"].median()
        atm_iv = atm_tight if (not np.isnan(atm_tight) and atm_tight > 0) else (put_iv.mean() + call_iv.mean()) / 2
        if atm_iv <= 0 or np.isnan(atm_iv):
            rows.append({"date": d, "expiry_date": exp, "skew_slope": np.nan})
            continue
        slope = float((put_iv.mean() - call_iv.mean()) / atm_iv)
        rows.append({"date": d, "expiry_date": exp, "skew_slope": slope})
    return pd.DataFrame(rows)


def build_volatility_table_from_research(
    research_parquet_path: Path,
    output_parquet_path: Path,
    early_minutes: int = 45,
    jump_quantile: float = 0.95,
    add_terciles: bool = True,
    add_skew: bool = True,
) -> pd.DataFrame:
    """
    Load research table, get spot (underlying_close) per datetime, compute daily RV/BPV and optional rv_early,
    add jump_flag, rv_tercile, mean_iv_sq, and (Phase 4) daily IV skew slope.
    RV and BPV are stored ANNUALIZED (matching IV² units).
    Save to output_parquet_path; return DataFrame.
    """
    print("Loading intraday options panel...")
    df = pd.read_parquet(research_parquet_path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["datetime"] = pd.to_datetime(df["datetime"])
    
    # ── ROOT CAUSE FIX ────────────────────────────────────────────────────────
    # Some strikes report a corrupted underlying_close (e.g., exactly 50% of true value).
    # Using drop_duplicates randomly selects one, causing false 50% crash/spikes 
    # and inflating RV to 4,300+. Taking the median filters out the buggy minority.
    spot_df = df.groupby(["datetime", "date"], as_index=False)["underlying_close"].median()
    spot_df = spot_df.sort_values("datetime").reset_index(drop=True)
    # ─────────────────────────────────────────────────────────────────────────

    print(f"Computing daily RV and BPV from {len(spot_df)} 1-min bars...")
    daily = compute_daily_rv_bpv(spot_df, "datetime", "underlying_close", "date")

    # ── Expanding-Window RV Cap (BANKNIFTY only) ──────────────────────────
    # BANKNIFTY had corrupted spot data producing artificial 50% crashes and
    # RV values up to 4,300+. The expanding 97th pct cap winsorises these.
    # NIFTY and FINNIFTY have clean spot data — their extreme RV days (e.g.
    # March 2020) are genuine and must remain uncapped so HAR and the
    # IV/RV ratio filter are calibrated against real volatility history.
    from _config import UNDERLYING as _underlying

    if _underlying == "BANKNIFTY":
        # 1) rv: strict series — expanding 97th pct cap
        rv_vals = daily["rv"].values
        n = len(rv_vals)
        expanding_caps = np.full(n, np.nan)
        for i in range(1, n):
            hist_for_cap = rv_vals[:i]
            valid = hist_for_cap[~np.isnan(hist_for_cap)]
            if len(valid) > 30:
                expanding_caps[i] = float(np.nanpercentile(valid, 97))
            else:
                expanding_caps[i] = np.nan

        print(f"  [BANKNIFTY] Applying expanding-window RV cap (97th pct)...")
        daily["rv"] = np.where(
            ~np.isnan(expanding_caps) & (daily["rv"].values > expanding_caps),
            expanding_caps,
            daily["rv"].values
        )
        daily["bpv"] = np.where(
            ~np.isnan(expanding_caps) & (daily["bpv"].values > expanding_caps),
            expanding_caps,
            daily["bpv"].values
        )
        daily["rv_minus_bpv"] = (daily["rv"] - daily["bpv"]).clip(lower=0)

    # 2) rv_hmm: BANKNIFTY-only dual series — cap but do NOT null gap days
    if _underlying == "BANKNIFTY":
        raw_vals = daily["rv_raw_uncapped"].values
        n = len(raw_vals)
        hmm_caps = np.full(n, np.nan)
        for i in range(1, n):
            hist = raw_vals[:i]
            valid = hist[~np.isnan(hist)]
            if len(valid) > 30:
                hmm_caps[i] = float(np.nanpercentile(valid, 97))
            else:
                hmm_caps[i] = np.nan

        daily["rv_hmm"] = np.where(
            ~np.isnan(hmm_caps) & ~np.isnan(raw_vals) & (raw_vals > hmm_caps),
            hmm_caps,
            raw_vals
        )
        print(f"  [BANKNIFTY] rv_hmm built: "
              f"{(~np.isnan(daily['rv_hmm'])).sum()} non-null values "
              f"(vs {(~np.isnan(daily['rv'])).sum()} in gap-filtered rv)")
    # ───────────────────────────────────────────────────────────────────────
    
    # Clean up temporary column
    daily = daily.drop(columns=["rv_raw_uncapped"], errors="ignore")
    # ─────────────────────────────────────────────────────────────────────────

    daily = add_jump_flag(daily, "rv_minus_bpv", threshold_quantile=jump_quantile)
    if add_terciles:
        daily = add_rv_terciles(daily, "rv")

    early_df = compute_early_rv(spot_df, "datetime", "underlying_close", "date", first_n_bars=early_minutes)
    daily = daily.merge(early_df, on="date", how="left")

    # Compute rolling percentile rank of rv_early
    # This is what D's rv_early_percentile_min filter actually reads.
    # Use expanding window (same approach as B3 HAR — no look-ahead).
    if "rv_early" in daily.columns:
        rv_early_vals = daily["rv_early"].values.astype(float)
        n = len(rv_early_vals)
        pct_ranks = np.full(n, np.nan)
        for i in range(1, n):
            window = rv_early_vals[:i]
            valid = window[~np.isnan(window)]
            if len(valid) > 0 and not np.isnan(rv_early_vals[i]):
                pct_ranks[i] = np.sum(valid <= rv_early_vals[i]) / len(valid)
        daily["rv_early_percentile"] = pct_ranks

    # Issue 2.2: Add daily mean cross-sectional IV² for the iv_rv_ratio filter
    if "iv" in df.columns:
        daily_iv_sq = (
            df.groupby("date")["iv"]
            .apply(lambda x: np.nanmean(x.dropna().values**2))
            .reset_index()
        )
        daily_iv_sq.columns = ["date", "mean_iv_sq"]
        daily = daily.merge(daily_iv_sq, on="date", how="left")

    # Phase 4: IV skew slope (daily, per expiry then averaged to daily level)
    if add_skew and "iv" in df.columns and "expiry_date" in df.columns:
        skew_df = compute_iv_skew_slope(df)
        if len(skew_df) > 0:
            # Average across expiries per day for the vol table
            daily_skew = skew_df.groupby("date")["skew_slope"].mean().reset_index()
            daily = daily.merge(daily_skew, on="date", how="left")

    # 30-day rolling mean RV for IV/RV ratio gate
    daily = daily.sort_values("date").reset_index(drop=True)
    # After computing rv in B1, before computing rv_rolling_30d:
    # Expanding-window 99th percentile cap to avoid full-sample look-ahead
    rv_vals = daily['rv'].values.astype(float)
    rv_99_expanding = np.full(len(rv_vals), np.nan)
    for i in range(30, len(rv_vals)):
        valid = rv_vals[:i][~np.isnan(rv_vals[:i])]
        if len(valid) > 10:
            rv_99_expanding[i] = float(np.nanpercentile(valid, 99))
    daily['rv'] = np.where(
        ~np.isnan(rv_99_expanding) & (daily['rv'].values > rv_99_expanding),
        rv_99_expanding,
        daily['rv'].values
    )
    daily["rv_rolling_30d"] = (
        daily["rv"]
        .rolling(window=30, min_periods=5)
        .mean()
        .shift(1) # CRITICAL: Ensure day T uses mean of [T-30, T-1] to avoid look-ahead
    )

    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(output_parquet_path, index=False)
    return daily



def main():
    """Build volatility table (with skew slope) for configured underlying."""
    from _config import research_parquet, volatility_table_parquet, volatility_table_csv, manual_dir

    research_path = research_parquet()
    out_path = volatility_table_parquet()
    csv_path = volatility_table_csv()
    if not research_path.exists():
        print(f"Research file not found: {research_path}. Run A3_compute_greeks_iv.py first.")
        return
    print(f"Building volatility table from {research_path.name} -> {out_path.name}")
    daily = build_volatility_table_from_research(
        research_path,
        out_path,
        early_minutes=45,
        jump_quantile=0.95,
        add_terciles=True,
    )
    manual_dir().mkdir(parents=True, exist_ok=True)
    daily.to_csv(csv_path, index=False)
    print(f"CSV: {csv_path}")
    print("Done.")


if __name__ == "__main__":
    main()
