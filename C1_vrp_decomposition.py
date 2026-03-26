"""
VRP Decomposition — Phase 3 + Phase 4 Upgrade.

Computes:
  1. Forward VRP per trade: VRP_forward = K_var² - RV_forward(t, T)
     (horizon-consistent; works in variance space)
  2. Diffusion VRP:  IV_diffusive² - BPV   (continuous component)
  3. Jump VRP:       K_var - BPV            (jump component = total implied - diffusion)
  4. Skew VRP:       skew_slope from vol table (sign indicates call vs. put richness)
  5. P&L linkage regression: daily_pnl ~ (RV_forward - K_var)
     Tests: P&L ≈ ½·Γ·S²·(σ_real² - σ_impl²)

All components are merged into the trade file and saved to:
  {UNDERLYING}_vrp_decomposition.parquet

Run after:
  - D_backtest_engine.py      (trades file)
  - variance_swap_replication.py       (K_var)
  - volatility_metrics.py              (RV, BPV, skew_slope)
  - garch_volatility.py                (cond_vol for Model 4 regressor)
"""
import numpy as np
import pandas as pd
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADERS
# ─────────────────────────────────────────────────────────────────────────────

def _load_trades(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    for c in ["entry_date", "exit_date", "entry_datetime", "exit_datetime", "entry_expiry"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    return df


def _load_vol_table(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


def _load_variance_swap(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.normalize()
    return df


def _load_spot(research_path: Path) -> pd.DataFrame:
    """Load spot series from research parquet for forward RV computation."""
    df = pd.read_parquet(research_path, columns=["datetime", "date", "underlying_close"])
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["datetime"] = pd.to_datetime(df["datetime"])
    spot = df.groupby(["datetime", "date"], as_index=False)["underlying_close"].median()
    spot = spot.sort_values("datetime").reset_index(drop=True)
    return spot

def _load_atm_iv(research_path: Path) -> pd.DataFrame:
    """
    Load daily ATM IV per expiry from research parquet.
    Used as fallback for k_var_entry when B4 variance swap coverage is insufficient.
    ATM IV² is the model-dependent implied variance approximation.
    """
    try:
        df = pd.read_parquet(research_path, columns=["date", "expiry_date", "iv", "underlying_close", "strike_price"])
    except Exception:
        return pd.DataFrame(columns=["entry_date_norm", "entry_expiry_norm", "iv_atm_sq"])

    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.normalize()
    df = df.dropna(subset=["iv", "underlying_close", "strike_price"])
    df = df[df["iv"] > 0]

    # ATM = strike closest to spot for each (date, expiry)
    df["moneyness"] = (df["strike_price"] - df["underlying_close"]).abs()
    atm = (
        df.sort_values("moneyness")
        .groupby(["date", "expiry_date"], as_index=False)
        .first()[["date", "expiry_date", "iv"]]
    )
    atm["iv_atm_sq"] = atm["iv"] ** 2
    atm = atm.rename(columns={"date": "entry_date_norm", "expiry_date": "entry_expiry_norm"})
    return atm[["entry_date_norm", "entry_expiry_norm", "iv_atm_sq"]]


# ─────────────────────────────────────────────────────────────────────────────
# FORWARD RV PER TRADE
# ─────────────────────────────────────────────────────────────────────────────

def compute_forward_rv_for_trades(
    trades: pd.DataFrame,
    spot: pd.DataFrame,
) -> pd.Series:
    """
    Compute forward realised variance from entry to expiry for each trade.
    Returns a Series aligned to trades.index.
    """
    from B1_volatility_metrics import compute_forward_rv

    spot = spot.copy()

    fwd_rv = []
    for _, row in trades.iterrows():
        entry = row.get("entry_date")
        entry_dt = row.get("entry_datetime")   # exact timestamp from ShortPosition
        expiry = row.get("entry_expiry")
        if pd.isna(entry) or pd.isna(expiry):
            fwd_rv.append(np.nan)
            continue
        rv = compute_forward_rv(
            spot_df=spot,
            entry_date=entry,
            expiry_date=expiry,
            entry_datetime=entry_dt,    # exact timestamp slice (Issue 1.3)
            datetime_col="datetime",
            price_col="underlying_close",
            date_col="date",
            annualise=True,             # match K_var units (Issue 1.2)
        )
        fwd_rv.append(rv)
    return pd.Series(fwd_rv, index=trades.index, name="rv_forward")


# ─────────────────────────────────────────────────────────────────────────────
# VRP COMPONENTS
# ─────────────────────────────────────────────────────────────────────────────

def merge_vrp_components(
    trades: pd.DataFrame,
    vol_table: pd.DataFrame,
    var_swap: pd.DataFrame,
    rv_forward: pd.Series,
    atm_iv_df: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Merge all VRP components onto the trade file.

    Adds columns:
      k_var_entry         — model-free implied variance strike at entry date + expiry
      rv_forward          — forward realised variance (entry → expiry)
      vrp_forward         — K_var - RV_forward (positive = premium received)
      bpv_entry           — bipower variation at entry date (diffusion proxy)
      vrp_diffusion       — K_var - BPV  (diffusion VRP component)
      vrp_jump            — BPV - RV_forward  (jump VRP component; may be negative)
      skew_slope_entry    — IV surface skew slope at entry date
    """
    df = trades.copy()
    df["entry_date_norm"] = pd.to_datetime(df["entry_date"]).dt.normalize()
    if "entry_expiry" in df.columns:
        df["entry_expiry_norm"] = pd.to_datetime(df["entry_expiry"]).dt.normalize()

    # 1. K_var from variance swap table (match on entry_date + expiry_date)
    # D_backtest_engine.py already attaches it, but we re-fetch just in case.
    if "k_var_entry" in df.columns:
        df = df.drop(columns=["k_var_entry"])

    if "entry_expiry_norm" in df.columns and var_swap is not None:
        vs = var_swap.rename(columns={"date": "entry_date_norm", "expiry_date": "entry_expiry_norm"})
        vs = vs[["entry_date_norm", "entry_expiry_norm", "K_var"]].rename(columns={"K_var": "k_var_entry"})
        df = df.merge(vs, on=["entry_date_norm", "entry_expiry_norm"], how="left")
        # ── Fallback: fill missing K_var with ATM IV² ─────────────────────────────
        # K_var requires full OTM strike coverage (B4); only ~36% of trades have it.
        # For remaining trades, IV_ATM² serves as the model-dependent approximation.
        # Source is tracked in k_var_source for dissertation disclosure.
        if atm_iv_df is not None and not atm_iv_df.empty:
            df = df.merge(atm_iv_df, on=["entry_date_norm", "entry_expiry_norm"], how="left")
            df["k_var_source"] = np.where(
                df["k_var_entry"].notna(), "model_free",
                np.where(df["iv_atm_sq"].notna(), "iv_sq_fallback", "missing")
            )
            df["k_var_entry"] = df["k_var_entry"].fillna(df["iv_atm_sq"])
            df.drop(columns=["iv_atm_sq"], inplace=True)
        else:
            df["k_var_source"] = np.where(df["k_var_entry"].notna(), "model_free", "missing")
    
        n_mf  = (df["k_var_source"] == "model_free").sum()
        n_fb  = (df["k_var_source"] == "iv_sq_fallback").sum()
        n_mis = (df["k_var_source"] == "missing").sum()
        print(f"  k_var coverage: model_free={n_mf}, iv_sq_fallback={n_fb}, missing={n_mis}")
    else:
        df["k_var_entry"] = np.nan

    # 2. Forward RV
    df["rv_forward"] = rv_forward.values

    # 3. VRP_forward
    df["vrp_forward"] = df["k_var_entry"] - df["rv_forward"]

    # 4. BPV from vol table (diffusion component)
    if vol_table is not None and "bpv" in vol_table.columns:
        vt_bpv = vol_table[["date", "bpv", "rv"]].rename(columns={"date": "entry_date_norm"})
        df = df.merge(vt_bpv, on="entry_date_norm", how="left")
        df.rename(columns={"bpv": "bpv_entry", "rv": "rv_entry_daily"}, inplace=True)
        df["vrp_diffusion"] = df["k_var_entry"] - df["bpv_entry"]
        df["vrp_jump"]      = df["bpv_entry"]  - df["rv_forward"]
    else:
        df["bpv_entry"]    = np.nan
        df["vrp_diffusion"] = np.nan
        df["vrp_jump"]      = np.nan

    # 5. Skew slope
    if vol_table is not None and "skew_slope" in vol_table.columns:
        sk = vol_table[["date", "skew_slope"]].rename(columns={"date": "entry_date_norm"})
        df = df.merge(sk, on="entry_date_norm", how="left")
        df.rename(columns={"skew_slope": "skew_slope_entry"}, inplace=True)
    else:
        df["skew_slope_entry"] = np.nan

    df.drop(columns=["entry_date_norm", "entry_expiry_norm"], errors="ignore", inplace=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# P&L LINKAGE REGRESSION  (Model 5 of the paper)
# ─────────────────────────────────────────────────────────────────────────────

def run_pnl_linkage_regression(trade_df: pd.DataFrame) -> None:
    """
    Regress daily net P&L on (K_var - RV_forward).
    Runs twice: (A) model-free K_var subsample only, (B) full sample.
    A significant positive β confirms the strategy harvests variance premium.
    """
    try:
        import statsmodels.api as sm
    except ImportError:
        print("statsmodels not installed. pip install statsmodels")
        return

    required = {"entry_date", "pnl_net", "vrp_forward"}
    if not required.issubset(trade_df.columns):
        print(f"Missing columns for P&L linkage regression: {required - set(trade_df.columns)}")
        return

    def _run_single(df_subset, label):
        daily = (
            df_subset.groupby(pd.to_datetime(df_subset["entry_date"]).dt.normalize())
            .agg(daily_pnl=("pnl_net", "sum"), vrp_forward=("vrp_forward", "mean"))
            .dropna()
        )
        if len(daily) < 20:
            print(f"  [{label}] Insufficient observations ({len(daily)}), skipping.")
            return
        y = daily["daily_pnl"].values
        X = sm.add_constant(daily["vrp_forward"].values)
        model = sm.OLS(y, X).fit()
        corr = np.corrcoef(daily["vrp_forward"], daily["daily_pnl"])[0, 1]
        print("\n" + "=" * 80)
        print(f"MODEL 5 [{label}]: daily_pnl ~ (K_var - RV_forward)  [n_days={len(daily)}]")
        print("=" * 80)
        print(model.summary().as_text())
        print(f"Pearson r (VRP_forward, daily_pnl): {corr:.4f}")

        # Robust variant
        try:
            rlm = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
            print(f"\n  [{label}] ROBUST (Huber's T):")
            print(rlm.summary().as_text())
        except Exception:
            pass

        # HAC variant
        try:
            hac = sm.OLS(y, X).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
            print(f"\n  [{label}] OLS + HAC (Newey-West):")
            print(hac.summary().as_text())
        except Exception:
            pass

        return model

    # (A) Model-free K_var only — cleanest signal, cite this in dissertation
    if "k_var_source" in trade_df.columns:
        mf_df = trade_df[trade_df["k_var_source"] == "model_free"]
        _run_single(mf_df, "MODEL-FREE K_var only")

    # (B) Full sample — K_var + IV² fallback
    return _run_single(trade_df, "FULL SAMPLE (K_var + IV² fallback)")


# ─────────────────────────────────────────────────────────────────────────────
# VRP DECOMPOSITION REGRESSION  (Model 4 of the paper)
# ─────────────────────────────────────────────────────────────────────────────

def run_vrp_decomposition_regression(trade_df: pd.DataFrame) -> None:
    """
    Regress DAILY net P&L on daily-aggregated VRP decomposition components.
    Runs at daily granularity to match skew_slope_entry (a daily signal).
        daily_pnl ~ vrp_diffusion + vrp_jump + skew_slope_entry
    """
    try:
        import statsmodels.api as sm
    except ImportError:
        print("statsmodels not installed.")
        return

    required = {"entry_date", "pnl_net", "vrp_diffusion", "vrp_jump"}
    if not required.issubset(trade_df.columns):
        print(f"Missing columns for Model 4: {required - set(trade_df.columns)}")
        return

    agg_dict = {
        "pnl_net":       ("pnl_net",       "sum"),
        "vrp_diffusion": ("vrp_diffusion",  "mean"),
        "vrp_jump":      ("vrp_jump",       "mean"),
    }
    if "skew_slope_entry" in trade_df.columns:
        agg_dict["skew_slope_entry"] = ("skew_slope_entry", "first")  # daily signal, same for all trades that day

    daily = (
        trade_df.groupby(pd.to_datetime(trade_df["entry_date"]).dt.normalize())
        .agg(**agg_dict)
        .dropna()
        .reset_index(drop=True)
    )

    if len(daily) < 20:
        print(f"Insufficient daily obs for Model 4 ({len(daily)}). Check skew_slope coverage in B1.")
        return

    y = daily["pnl_net"].values
    X_cols = [c for c in ["vrp_diffusion", "vrp_jump", "skew_slope_entry"] if c in daily.columns]
    X = sm.add_constant(daily[X_cols])
    model = sm.OLS(y, X).fit()

    print("\n" + "=" * 80)
    print(f"MODEL 4 [DAILY]: daily_pnl ~ VRP_diffusion + VRP_jump + skew_slope  [n_days={len(daily)}]")
    print("=" * 80)
    print(model.summary().as_text())

    # Robust variant
    try:
        rlm = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
        print("\n  [MODEL 4] ROBUST (Huber's T):")
        print(rlm.summary().as_text())
    except Exception:
        pass

    # HAC variant
    try:
        hac = sm.OLS(y, X).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
        print("\n  [MODEL 4] OLS + HAC (Newey-West):")
        print(hac.summary().as_text())
    except Exception:
        pass

    return model


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def build_vrp_decomposition(
    trades_path: Path,
    vol_table_path: Path,
    var_swap_path: Path,
    research_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    """
    Full VRP decomposition pipeline.
    Returns enriched trade DataFrame with all VRP component columns.
    """
    trades    = _load_trades(trades_path)
    vol_table = _load_vol_table(vol_table_path) if vol_table_path.exists() else None
    var_swap  = _load_variance_swap(var_swap_path) if var_swap_path.exists() else None
    spot      = _load_spot(research_path)
    atm_iv_df = _load_atm_iv(research_path)

    print(f"  Computing forward RV for {len(trades)} trades...")
    rv_fwd = compute_forward_rv_for_trades(trades, spot)

    print("  Merging VRP components...")
    enriched = merge_vrp_components(trades, vol_table, var_swap, rv_fwd, atm_iv_df=atm_iv_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_parquet(output_path, index=False)

    # Summary stats on VRP components
    for col in ["vrp_forward", "vrp_diffusion", "vrp_jump", "skew_slope_entry"]:
        if col in enriched.columns and enriched[col].notna().sum() > 0:
            vals = enriched[col].dropna()
            print(f"  {col}: mean={vals.mean():.6f}  std={vals.std():.6f}  "
                  f"pct_pos={100*(vals>0).mean():.1f}%  n={len(vals)}")

    return enriched


def main(trades_path=None, output_suffix=""):
    """Run VRP decomposition for configured underlying."""
    from _config import (
        trades_short_parquet, volatility_table_parquet, variance_swap_parquet,
        research_parquet, vrp_decomposition_parquet, manual_dir, UNDERLYING,
    )

    tp  = Path(trades_path) if trades_path else trades_short_parquet()
    vtp = volatility_table_parquet()
    vsp = variance_swap_parquet()
    rp  = research_parquet()
    
    # Output path with optional suffix for multi-strategy runs
    base_out = vrp_decomposition_parquet()
    out = base_out.parent / (base_out.stem + output_suffix + base_out.suffix)

    if not tp.exists():
        print(f"Trades file not found: {tp}. Run D_backtest_engine.py first.")
        return
    if not rp.exists():
        print(f"Research file not found: {rp}. Run A3_compute_greeks_iv.py first.")
        return

    print(f"Running VRP decomposition for {UNDERLYING}...")
    enriched = build_vrp_decomposition(tp, vtp, vsp, rp, out)

    # Run P&L linkage regression (Model 5)
    run_pnl_linkage_regression(enriched)

    # Run VRP decomposition regression (Model 4)
    run_vrp_decomposition_regression(enriched)

    # Save summary CSV
    summary_cols = [c for c in [
        "entry_date", "exit_date", "pnl_net", "k_var_entry",
        "rv_forward", "vrp_forward", "vrp_diffusion", "vrp_jump", "skew_slope_entry"
    ] if c in enriched.columns]
    csv_path = manual_dir() / f"{UNDERLYING}_vrp_decomposition_summary.csv"
    manual_dir().mkdir(parents=True, exist_ok=True)
    enriched[summary_cols].to_csv(csv_path, index=False)
    print(f"\nSaved: {out}")
    print(f"CSV:   {csv_path}")


if __name__ == "__main__":
    main()
