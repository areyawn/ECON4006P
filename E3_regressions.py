import sys
import os

# ─── Layer-Awareness Override ───
if len(sys.argv) > 1:
    os.environ["UNDERLYING"] = sys.argv[1]

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

from _config import (trades_short_parquet, volatility_table_parquet, research_parquet,
                    manual_dir, UNDERLYING, vrp_decomposition_parquet)

# Allow sys.argv[2] to override the trades file
if len(sys.argv) > 2:
    TRADES_FILE = Path(sys.argv[2])
else:
    from _config import trades_short_parquet
    TRADES_FILE = trades_short_parquet()
    
VOL_FILE = volatility_table_parquet()
RESEARCH_FILE = research_parquet()


def _apply_date_cutoff(df, date_col="entry_date"):
    """Truncate BANKNIFTY/FINNIFTY data at SEBI structural break (2024-11-19)."""
    from _config import get_backtest_end_date
    end = get_backtest_end_date()
    if end is None or df is None:
        return df
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    return df[df[date_col].dt.date <= end]


def load_trades():
    if not TRADES_FILE.exists():
        print("Trades file not found. Run D_backtest_engine.py first.")
        return None
    df = pd.read_parquet(TRADES_FILE)
    for c in ["entry_datetime", "exit_datetime", "entry_date", "exit_date"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    df = _apply_date_cutoff(df)
    return df


def add_dte(df):
    df = df.copy()
    if "entry_expiry" in df.columns and "entry_date" in df.columns:
        df["entry_expiry"] = pd.to_datetime(df["entry_expiry"], errors="coerce")
        df["DTE"] = (df["entry_expiry"] - df["entry_date"]).dt.days
    return df


def zscore_regressors(X: pd.DataFrame) -> pd.DataFrame:
    """
    Z-score standardise all numeric columns in X (zero mean, unit variance).
    Skips 'const' column if present so the intercept is unaffected.
    Columns with zero variance are left as-is to avoid division by zero.
    """
    X_out = X.copy()
    for col in X_out.columns:
        if col == "const":
            continue
        if pd.api.types.is_numeric_dtype(X_out[col]):
            std = X_out[col].std()
            if std > 0:
                X_out[col] = (X_out[col] - X_out[col].mean()) / std
    return X_out


def run_regressions():
    df = load_trades()
    if df is None or len(df) < 10:
        print("Need at least 10 trades for regression.")
        return
    df = add_dte(df)
    df = df.dropna(subset=["pnl_pct"])
    y = df["pnl_pct"].values

    try:
        import statsmodels.api as sm
    except ImportError:
        print("statsmodels not installed. pip install statsmodels")
        return

    results = []
    X_bases = []
    model2 = None
    model3 = None

    if "entry_iv_percentile" in df.columns:
        X_bases.append("entry_iv_percentile")
    if "DTE" in df.columns:
        X_bases.append("DTE")
    if "entry_gamma_pair" in df.columns:
        X_bases.append("entry_gamma_pair")
    if "entry_theta_pair" in df.columns:
        X_bases.append("entry_theta_pair")
    if "rv_tercile" in df.columns:
        X_bases.append("rv_tercile")
    if "jump_flag" in df.columns:
        X_bases.append("jump_flag")

    if not X_bases:
        print("No covariates found in trades (need entry_iv_percentile, DTE, gamma_pair, theta_pair, rv_tercile, jump_flag).")
        return

    X_df = df[[c for c in X_bases if c in df.columns]].copy()
    X_df = X_df.fillna(X_df.median())
    X_df = zscore_regressors(X_df)
    X_df = sm.add_constant(X_df)
    model = sm.OLS(y, X_df).fit()
    print("\n" + "=" * 80)
    print("TRADE-LEVEL REGRESSION: pnl_pct ~ constant + IV + DTE + gamma + theta + rv_tercile + jump_flag")
    print("=" * 80)
    print(model.summary().as_text())
    results.append({"spec": "base", "rsquared": model.rsquared, "params": model.params.to_dict()})

    # ── MODEL 1b: ROBUST REGRESSION (Huber's T) ──────────────────────────
    rlm_model = None
    try:
        rlm_model = sm.RLM(y, X_df, M=sm.robust.norms.HuberT()).fit()
        print("\n" + "-" * 80)
        print("MODEL 1b: ROBUST REGRESSION (Huber's T)")
        print("-" * 80)
        print(rlm_model.summary().as_text())
        results.append({"spec": "robust_huber", "params": rlm_model.params.to_dict()})
    except Exception as e:
        print(f"RLM failed: {e}")

    # ── MODEL 1c: OLS WITH HAC (Newey-West) STANDARD ERRORS ─────────────
    hac_model = None
    try:
        hac_model = sm.OLS(y, X_df).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
        print("\n" + "-" * 80)
        print("MODEL 1c: OLS WITH HAC (NEWEY-WEST) STANDARD ERRORS")
        print("-" * 80)
        print(hac_model.summary().as_text())
        results.append({"spec": "ols_hac", "rsquared": hac_model.rsquared})
    except Exception as e:
        print(f"HAC model failed: {e}")

    # ── MODEL 1d: LOGIT (Win/Loss Binary) ───────────────────────────────
    logit_model = None
    try:
        y_binary = (df["pnl_pct"] > 0).astype(int).values
        logit_model = sm.Logit(y_binary, X_df).fit(disp=0)
        print("\n" + "-" * 80)
        print("MODEL 1d: LOGIT — Pr(pnl > 0) ~ covariates")
        print("-" * 80)
        print(logit_model.summary().as_text())

        # Marginal effects at means for interpretability
        mfx = logit_model.get_margeff()
        print("\nMarginal Effects at Means:")
        print(mfx.summary().as_text())
        results.append({"spec": "logit", "pseudo_rsquared": logit_model.prsquared})
    except Exception as e:
        print(f"Logit failed: {e}")

    garch_path = RESEARCH_FILE.parent / RESEARCH_FILE.name.replace("research", "garch_cond_vol")
    if garch_path.exists():
        garch_df = pd.read_parquet(garch_path)
        garch_df["date"] = pd.to_datetime(garch_df["date"]).dt.normalize()
        df["entry_date_norm"] = pd.to_datetime(df["entry_date"]).dt.normalize()
        df = df.merge(
            garch_df[["date", "cond_vol_garch"]].rename(columns={"date": "entry_date_norm", "cond_vol_garch": "cond_vol_entry"}),
            on="entry_date_norm",
            how="left",
        )
        if "cond_vol_entry" in df.columns and df["cond_vol_entry"].notna().sum() > 5:
            X_df2 = df[[c for c in X_bases if c in df.columns]].copy()
            X_df2["cond_vol_entry"] = df["cond_vol_entry"]
            X_df2 = X_df2.fillna(X_df2.median())
            X_df2 = zscore_regressors(X_df2)
            X_df2 = sm.add_constant(X_df2)
            model2 = sm.OLS(y, X_df2).fit()
            print("\n" + "-" * 80)
            print("WITH GARCH CONDITIONAL VOL AT ENTRY")
            print("-" * 80)
            print(model2.summary().as_text())
            results.append({"spec": "with_garch", "rsquared": model2.rsquared})

    # Model 3: Full model with GARCH + VRP proxy
    if "entry_date_norm" not in df.columns:
        df["entry_date_norm"] = pd.to_datetime(df["entry_date"]).dt.normalize()
    if VOL_FILE.exists():
        vol_df = pd.read_parquet(VOL_FILE)
        vol_df["date"] = pd.to_datetime(vol_df["date"])
        vol_df["date_norm"] = vol_df["date"].dt.normalize()
        if "vrp_proxy" in vol_df.columns:
            df = df.merge(
                vol_df[["date_norm", "vrp_proxy"]].rename(columns={"date_norm": "entry_date_norm", "vrp_proxy": "vrp_proxy_entry"}),
                on="entry_date_norm",
                how="left",
            )
            if "vrp_proxy_entry" in df.columns and df["vrp_proxy_entry"].notna().sum() > 5:
                X_df3 = df[[c for c in X_bases if c in df.columns]].copy()
                if "cond_vol_entry" in df.columns:
                    X_df3["cond_vol_entry"] = df["cond_vol_entry"]
                X_df3["vrp_proxy_entry"] = df["vrp_proxy_entry"]
                X_df3 = X_df3.fillna(X_df3.median())
                X_df3 = zscore_regressors(X_df3)
                X_df3 = sm.add_constant(X_df3)
                model3 = sm.OLS(y, X_df3).fit()
                print("\n" + "-" * 80)
                print("FULL MODEL: GARCH + VRP PROXY")
                print("-" * 80)
                print(model3.summary().as_text())
                results.append({"spec": "full_garch_vrp", "rsquared": model3.rsquared})

    manual_dir().mkdir(parents=True, exist_ok=True)
    out_file = manual_dir() / f"{UNDERLYING}_regression_short_summary.txt"
    with open(out_file, "w") as f:
        f.write("=" * 80 + "\n")
        f.write(f"REGRESSION SUMMARIES [{UNDERLYING}]\n")
        f.write("=" * 80 + "\n\n")

        f.write("-" * 80 + "\n")
        f.write("MODEL 1: BASE REGRESSION\n")
        f.write("-" * 80 + "\n")
        f.write(model.summary().as_text() + "\n\n")

        if rlm_model is not None:
            f.write("-" * 80 + "\n")
            f.write("MODEL 1b: ROBUST REGRESSION (Huber's T)\n")
            f.write("-" * 80 + "\n")
            f.write(rlm_model.summary().as_text() + "\n\n")

        if hac_model is not None:
            f.write("-" * 80 + "\n")
            f.write("MODEL 1c: OLS WITH HAC (NEWEY-WEST) STANDARD ERRORS\n")
            f.write("-" * 80 + "\n")
            f.write(hac_model.summary().as_text() + "\n\n")

        if logit_model is not None:
            f.write("-" * 80 + "\n")
            f.write("MODEL 1d: LOGIT — Pr(pnl > 0) ~ covariates\n")
            f.write("-" * 80 + "\n")
            f.write(logit_model.summary().as_text() + "\n\n")

        if model2 is not None:
            f.write("-" * 80 + "\n")
            f.write("MODEL 2: WITH GARCH CONDITIONAL VOL\n")
            f.write("-" * 80 + "\n")
            f.write(model2.summary().as_text() + "\n\n")

        if model3 is not None:
            f.write("-" * 80 + "\n")
            f.write("MODEL 3: FULL (GARCH + VRP)\n")
            f.write("-" * 80 + "\n")
            f.write(model3.summary().as_text() + "\n\n")
    # ============================================================
    # MODEL 4 & 5: VRP Decomposition Regressions  [Phase 3 + 4]
    # ============================================================
    vrp_path = vrp_decomposition_parquet()
    if vrp_path.exists():
        from C1_vrp_decomposition import run_vrp_decomposition_regression, run_pnl_linkage_regression
        vrp_df = pd.read_parquet(vrp_path)
        # Use the enriched trade file (contains vrp_forward, vrp_diffusion, vrp_jump, skew_slope_entry)
        print("\n" + "=" * 80)
        print("VRP DECOMPOSITION REGRESSIONS (from vrp_decomposition.parquet)")
        print("=" * 80)
        model4 = run_vrp_decomposition_regression(vrp_df)
        model5 = run_pnl_linkage_regression(vrp_df)
        manual_dir().mkdir(parents=True, exist_ok=True)
        out_file2 = manual_dir() / f"{UNDERLYING}_vrp_regression_summary.txt"
        with open(out_file2, "w") as f:
            f.write("=" * 80 + "\n")
            f.write(f"VRP REGRESSION SUMMARIES [{UNDERLYING}]\n")
            f.write("=" * 80 + "\n\n")
            if model4 is not None:
                f.write("-" * 80 + "\n")
                f.write("MODEL 4: VRP DECOMPOSITION\n")
                f.write("-" * 80 + "\n")
                f.write(model4.summary().as_text() + "\n\n")
            if model5 is not None:
                f.write("-" * 80 + "\n")
                f.write("MODEL 5: P&L LINKAGE (daily_pnl ~ VRP_forward)\n")
                f.write("-" * 80 + "\n")
                f.write(model5.summary().as_text() + "\n\n")
        print(f"VRP regression summaries written to {out_file2}")
    else:
        print("\nVRP decomposition file not found. Run vrp_decomposition.py first to enable Models 4 and 5.")

    return model


def run_chow_test(trades_df, break_date="2024-11-20"):
    """Chow structural break test at SEBI one-weekly-expiry rule date."""
    import statsmodels.api as sm
    from scipy import stats as scipy_stats

    df = trades_df.copy()
    df["entry_date_norm"] = pd.to_datetime(df["entry_date"]).dt.normalize()
    break_dt = pd.Timestamp(break_date)

    pre  = df[df["entry_date_norm"] < break_dt]
    post = df[df["entry_date_norm"] >= break_dt]

    if len(pre) < 30 or len(post) < 30:
        print(f"Insufficient data for Chow test (pre={len(pre)}, post={len(post)})")
        return None, None

    y_col = "pnl_pct"
    x_cols = [c for c in ["entry_iv_percentile", "DTE", "entry_gamma_pair",
                           "entry_theta_pair", "rv_tercile", "jump_flag"]
              if c in df.columns]

    if not x_cols:
        print("No covariates available for Chow test.")
        return None, None

    def _fit(subset):
        y = subset[y_col].values
        X = subset[x_cols].fillna(subset[x_cols].median())
        X = zscore_regressors(X)
        X = sm.add_constant(X)
        return sm.OLS(y, X).fit()

    model_full = _fit(df)
    model_pre  = _fit(pre)
    model_post = _fit(post)

    rss_full = model_full.ssr
    rss_pre  = model_pre.ssr
    rss_post = model_post.ssr
    k = len(x_cols) + 1  # including constant
    n = len(df)

    F_stat = ((rss_full - rss_pre - rss_post) / k) / ((rss_pre + rss_post) / (n - 2*k))
    p_val = 1 - scipy_stats.f.cdf(F_stat, k, n - 2*k)

    print(f"\n{'='*60}")
    print(f"CHOW TEST: Structural Break at {break_date} (SEBI Rule)")
    print(f"{'='*60}")
    print(f"Pre-break trades:  {len(pre)}")
    print(f"Post-break trades: {len(post)}")
    print(f"F-statistic:       {F_stat:.4f}")
    print(f"p-value:           {p_val:.4f}")
    if p_val < 0.05:
        print("→ REJECT H₀: Significant structural break detected.")
    else:
        print("→ FAIL TO REJECT H₀: No significant structural break.")

    return F_stat, p_val

def run_sebi_vrp_analysis(trades_df, break_date="2024-11-20"):
    """
    Pre/Post SEBI one-weekly-expiry rule analysis.
    Compares VRP magnitude, Sharpe, win rate, and stop-loss frequency
    across the structural break.
    """
    df = trades_df.copy()
    df["entry_date_norm"] = pd.to_datetime(df["entry_date"]).dt.normalize()
    break_dt = pd.Timestamp(break_date)

    pre  = df[df["entry_date_norm"] < break_dt]
    post = df[df["entry_date_norm"] >= break_dt]

    if len(pre) < 10 or len(post) < 10:
        print(f"Insufficient data for SEBI analysis (pre={len(pre)}, post={len(post)})")
        return

    from scipy.stats import ttest_ind

    print(f"\n{'='*60}")
    print(f"PRE/POST SEBI STRUCTURAL BREAK ANALYSIS ({break_date})")
    print(f"{'='*60}")

    for label, subset in [("Pre-SEBI", pre), ("Post-SEBI", post)]:
        n = len(subset)
        mean_pnl = subset["pnl_net"].mean()
        total_pnl = subset["pnl_net"].sum()
        wr = (subset["pnl_net"] > 0).mean() * 100
        stop_pct = (subset["exit_reason"] == "stop_loss").mean() * 100 if "exit_reason" in subset.columns else 0
        mean_pnl_pct = subset["pnl_pct"].mean() if "pnl_pct" in subset.columns else 0

        print(f"\n  [{label}] n={n}")
        print(f"    Total P&L:       ₹{total_pnl:,.0f}")
        print(f"    Mean P&L/trade:  ₹{mean_pnl:,.0f}")
        print(f"    Mean P&L %:      {mean_pnl_pct:.2f}%")
        print(f"    Win Rate:        {wr:.1f}%")
        print(f"    Stop-Loss Freq:  {stop_pct:.1f}%")

    # Welch's t-test on daily P&L
    pre_daily = pre.groupby("entry_date_norm")["pnl_net"].sum()
    post_daily = post.groupby("entry_date_norm")["pnl_net"].sum()
    if len(pre_daily) > 5 and len(post_daily) > 5:
        t_stat, p_val = ttest_ind(pre_daily.values, post_daily.values, equal_var=False)
        print(f"\n  Welch's t-test (daily P&L): t={t_stat:.3f}, p={p_val:.4f}")
        if p_val < 0.05:
            print("  → SIGNIFICANT difference in daily P&L across SEBI break.")
        else:
            print("  → No significant difference detected.")

    # Save
    from _config import manual_dir, UNDERLYING
    manual_dir().mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame([
        {"period": "Pre-SEBI", "n_trades": len(pre), "total_pnl": pre["pnl_net"].sum(),
         "mean_pnl": pre["pnl_net"].mean(), "win_rate": (pre["pnl_net"] > 0).mean()},
        {"period": "Post-SEBI", "n_trades": len(post), "total_pnl": post["pnl_net"].sum(),
         "mean_pnl": post["pnl_net"].mean(), "win_rate": (post["pnl_net"] > 0).mean()},
    ])
    summary.to_csv(manual_dir() / f"{UNDERLYING}_sebi_break_analysis.csv", index=False)
    print(f"  Saved: {UNDERLYING}_sebi_break_analysis.csv")


if __name__ == "__main__":
    model = run_regressions()

    # Run Chow test on existing trades
    from _config import trades_short_parquet
    trades_path = trades_short_parquet()
    if trades_path.exists():
        trades_df = pd.read_parquet(trades_path)
        if "pnl_pct" in trades_df.columns:
            run_chow_test(trades_df)
            run_sebi_vrp_analysis(trades_df)
        else:
            print("pnl_pct column not found in trades — skipping Chow test.")
    else:
        print(f"Trades file not found at {trades_path} — skipping Chow test.")
