"""
G1: Variance Swap P&L Analysis — Layer 1 VRP Existence Test

Tests the core hypothesis: K_var (implied variance) systematically exceeds
RV_realised (actual variance) in NSE index options.

Methodology: Britten-Jones & Neuberger (2000) model-free approach.
VRP = K_var - RV_forward (annualised, variance space)
Positive VRP → options systematically overpriced → short-vol has positive EV

Reads: B4 (K_var), B1 (vol_table), B3 (HAR-RV), C2 (HMM), existing C1 output
Writes: manual_dir / G1_vrp_existence / {UNDERLYING}_* (tables + charts)
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from _config import (
    UNDERLYING, variance_swap_parquet, volatility_table_parquet,
    har_rv_parquet, hmm_regime_parquet, vrp_decomposition_parquet,
    research_parquet, manual_dir,
)
from B1_volatility_metrics import compute_forward_rv


def load_all_data():
    """Load all required precomputed tables."""
    var_swap = pd.read_parquet(variance_swap_parquet())
    var_swap["date"] = pd.to_datetime(var_swap["date"]).dt.normalize()
    var_swap["expiry_date"] = pd.to_datetime(var_swap["expiry_date"]).dt.normalize()

    vol_table = pd.read_parquet(volatility_table_parquet())
    vol_table["date"] = pd.to_datetime(vol_table["date"]).dt.normalize()

    har = pd.read_parquet(har_rv_parquet())
    har["date"] = pd.to_datetime(har["date"]).dt.normalize()

    hmm = pd.read_parquet(hmm_regime_parquet())
    hmm["date"] = pd.to_datetime(hmm["date"]).dt.normalize()

    research = pd.read_parquet(
        research_parquet(),
        columns=["datetime", "date", "underlying_close"]
    )
    research["date"] = pd.to_datetime(research["date"]).dt.normalize()
    research["datetime"] = pd.to_datetime(research["datetime"])
    # ROOT CAUSE FIX: Some strikes report corrupted underlying_close (~50% of true).
    # Using drop_duplicates randomly picks one, causing false 50% crash/spikes.
    # Taking median filters out the buggy minority rows.
    spot = research.groupby(["datetime", "date"], as_index=False)["underlying_close"].median()
    spot = spot.sort_values("datetime").reset_index(drop=True)

    return var_swap, vol_table, har, hmm, spot


def compute_vrp_per_cycle(var_swap, spot, vol_table, har):
    """
    For each (date, expiry) cycle, compute:
      - RV_forward: annualised realised variance from entry date to expiry
      - VRP_realised: K_var - RV_forward
      - HAR gate: whether K_var > HAR-RV forecast (same gate as strategy entry)
    """
    records = []
    har_dict = dict(zip(har["date"], har["rv_forecast_har"]))
    rv_tercile_dict = dict(zip(vol_table["date"], vol_table.get("rv_tercile", pd.Series())))
    jump_dict = dict(zip(vol_table["date"], vol_table.get("jump_flag", pd.Series(dtype=float))))
    bpv_dict = dict(zip(vol_table["date"], vol_table.get("bpv", pd.Series(dtype=float))))

    total = len(var_swap)
    for i, row in var_swap.iterrows():
        if i % 500 == 0:
            print(f"  Processing cycle {i}/{total}...")
        entry_date = row["date"]
        expiry_date = row["expiry_date"]
        k_var = row["K_var"]
        t_years = row.get("T_years", np.nan)

        if pd.isna(k_var) or pd.isna(expiry_date) or t_years <= 0:
            continue

        # Pre-check: require at least 50 minute bars in the window
        # Fewer bars → variance estimate is too noisy to trust
        entry_dt  = pd.Timestamp(entry_date)
        expiry_dt = pd.Timestamp(expiry_date)
        spot_window = spot[
            (spot["date"] >= entry_dt) &
            (spot["date"] <= expiry_dt)
        ]
        if len(spot_window) < 50:
            records.append({
                "date": entry_date, "expiry_date": expiry_date,
                "k_var": k_var, "rv_forward": np.nan,
                "vrp_realised": np.nan, "bpv": np.nan,
                "har_forecast": har_dict.get(entry_date, np.nan),
                "har_gate_active": False, "rv_tercile": np.nan,
                "jump_flag": 0, "t_years": t_years,
            })
            continue

        # Compute forward RV from entry date to expiry
        rv_fwd = compute_forward_rv(
            spot_df=spot,
            entry_date=entry_date,
            expiry_date=expiry_date,
            entry_datetime=None,   # use start of day
            datetime_col="datetime",
            price_col="underlying_close",
            date_col="date",
            annualise=True,
        )

        # Outlier guard: annualised variance > 4.0 means vol > 200% — physically impossible
        # for any NSE index. These values indicate data corruption from sparse/missing bars.
        if not np.isnan(rv_fwd) and rv_fwd > 4.0:
            rv_fwd = np.nan

        har_forecast = har_dict.get(entry_date, np.nan)
        rv_tercile = rv_tercile_dict.get(entry_date, np.nan)
        jump_flag = jump_dict.get(entry_date, 0)
        bpv = bpv_dict.get(entry_date, np.nan)

        vrp_realised = k_var - rv_fwd if not np.isnan(rv_fwd) else np.nan
        har_gate_active = (k_var > har_forecast) if not np.isnan(har_forecast) else False

        records.append({
            "date": entry_date,
            "expiry_date": expiry_date,
            "k_var": k_var,
            "rv_forward": rv_fwd,
            "vrp_realised": vrp_realised,
            "bpv": bpv,
            "har_forecast": har_forecast,
            "har_gate_active": har_gate_active,
            "rv_tercile": rv_tercile,
            "jump_flag": jump_flag,
            "t_years": t_years,
        })

    return pd.DataFrame(records)


def run_vrp_existence_analysis(df):
    """Run all statistical tests and produce output tables."""
    out_dir = manual_dir() / "G1_vrp_existence"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_valid = df[df["vrp_realised"].notna()].copy()
    df_gated = df_valid[df_valid["har_gate_active"] == True].copy()

    results = {}

    for label, subset in [("all_cycles", df_valid), ("har_gated", df_gated)]:
        vrp = subset["vrp_realised"].dropna()
        if len(vrp) < 10:
            continue
        mean_vrp = vrp.mean()
        std_vrp = vrp.std()
        n = len(vrp)
        t_stat = mean_vrp / (std_vrp / np.sqrt(n))
        pct_positive = (vrp > 0).mean()

        # OLS: vrp_realised ~ 1 (is mean VRP significantly != 0?)
        model_a = sm.OLS(vrp.values, np.ones(len(vrp))).fit(cov_type="HC3")

        results[label] = {
            "n": n,
            "mean_vrp": mean_vrp,
            "median_vrp": vrp.median(),
            "std_vrp": std_vrp,
            "t_stat": t_stat,
            "p_value": model_a.pvalues[0],
            "pct_positive": pct_positive,
            "mean_k_var": subset["k_var"].mean(),
            "mean_rv_forward": subset["rv_forward"].mean(),
        }

    # Regime-conditional VRP table
    if "rv_tercile" in df_valid.columns and df_valid["rv_tercile"].notna().any():
        regime_table = df_valid.groupby(
            [df_valid["rv_tercile"].round(0), df_valid.get("hmm_regime", pd.Series(0, index=df_valid.index))]
        ).agg(
            n=("vrp_realised", "count"),
            mean_vrp=("vrp_realised", "mean"),
            pct_positive=("vrp_realised", lambda x: (x > 0).mean()),
        ).reset_index()
        regime_table.to_csv(out_dir / f"{UNDERLYING}_vrp_by_regime.csv", index=False)

    # Regressions
    regs = {}
    # Model B: vrp_realised ~ rv_tercile + jump_flag
    reg_df = df_valid[["vrp_realised", "rv_tercile", "jump_flag"]].dropna()
    if len(reg_df) > 30:
        X_b = sm.add_constant(reg_df[["rv_tercile", "jump_flag"]])
        model_b = sm.OLS(reg_df["vrp_realised"], X_b).fit(cov_type="HC3")
        regs["model_b"] = model_b.summary().as_text()

    # Save summary
    summary_rows = []
    for label, r in results.items():
        summary_rows.append({**r, "label": label, "underlying": UNDERLYING})
    pd.DataFrame(summary_rows).to_csv(out_dir / f"{UNDERLYING}_vrp_summary.csv", index=False)
    df_valid.to_parquet(out_dir / f"{UNDERLYING}_vrp_cycles.parquet", index=False)

    # Write regression summaries
    reg_path = out_dir / f"{UNDERLYING}_regressions.txt"
    with open(reg_path, "w") as f:
        f.write(f"VRP EXISTENCE REGRESSIONS — {UNDERLYING}\n{'='*60}\n\n")
        for name, summary in regs.items():
            f.write(f"{name}:\n{summary}\n\n")

    return results, df_valid


def produce_charts(df_valid, out_dir):
    """Time series and rolling mean charts."""
    df_sorted = df_valid.sort_values("date").dropna(subset=["vrp_realised"])

    # Chart 1: K_var vs RV_forward time series
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df_sorted["date"], df_sorted["k_var"], label="K_var (Implied)", alpha=0.7, linewidth=0.8)
    ax.plot(df_sorted["date"], df_sorted["rv_forward"], label="RV Realised", alpha=0.7, linewidth=0.8)
    ax.fill_between(df_sorted["date"],
                    df_sorted["k_var"], df_sorted["rv_forward"],
                    where=df_sorted["vrp_realised"] > 0,
                    alpha=0.2, color="green", label="VRP Positive")
    ax.fill_between(df_sorted["date"],
                    df_sorted["k_var"], df_sorted["rv_forward"],
                    where=df_sorted["vrp_realised"] < 0,
                    alpha=0.2, color="red", label="VRP Negative")
    ax.set_title(f"{UNDERLYING}: K_var vs RV Realised (2020–2025)")
    ax.set_xlabel("Date"); ax.set_ylabel("Annualised Variance")
    ax.legend(); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.tight_layout()
    fig.savefig(out_dir / f"{UNDERLYING}_kvar_vs_rv.png", dpi=150)
    plt.close()

    # Chart 2: Rolling 63-day mean VRP
    df_daily = df_sorted.groupby("date")["vrp_realised"].mean().reset_index()
    df_daily["rolling_vrp"] = df_daily["vrp_realised"].rolling(63, min_periods=20).mean()
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(df_daily["date"], df_daily["rolling_vrp"], linewidth=1.2, color="steelblue")
    ax.axhline(0, color="red", linewidth=0.8, linestyle="--")
    ax.fill_between(df_daily["date"], df_daily["rolling_vrp"], 0,
                    where=df_daily["rolling_vrp"] > 0, alpha=0.2, color="green")
    ax.fill_between(df_daily["date"], df_daily["rolling_vrp"], 0,
                    where=df_daily["rolling_vrp"] < 0, alpha=0.2, color="red")
    ax.set_title(f"{UNDERLYING}: 63-Day Rolling Mean VRP")
    ax.set_xlabel("Date"); ax.set_ylabel("Mean VRP (Annualised Variance)")
    plt.tight_layout()
    fig.savefig(out_dir / f"{UNDERLYING}_rolling_vrp.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    print(f"\n{'='*60}\nG1: VRP Existence Analysis — {UNDERLYING}\n{'='*60}")
    var_swap, vol_table, har, hmm, spot = load_all_data()
    print(f"Loaded {len(var_swap)} variance swap cycles")

    # Merge HMM regime onto var_swap for regime-conditional analysis
    var_swap = var_swap.merge(
        hmm[["date", "regime"]].rename(columns={"regime": "hmm_regime"}),
        on="date", how="left"
    )

    print("Computing forward RV per cycle...")
    df_cycles = compute_vrp_per_cycle(var_swap, spot, vol_table, har)
    print(f"Completed {len(df_cycles)} cycles with valid data")

    results, df_valid = run_vrp_existence_analysis(df_cycles)

    out_dir = manual_dir() / "G1_vrp_existence"
    produce_charts(df_valid, out_dir)

    # Print summary
    print(f"\n{'='*60}\nG1 RESULTS SUMMARY — {UNDERLYING}\n{'='*60}")
    for label, r in results.items():
        print(f"\n[{label}]")
        print(f"  N cycles:       {r['n']}")
        print(f"  Mean VRP:       {r['mean_vrp']:.6f}  ({r['mean_vrp']*100:.3f}% annualised variance)")
        print(f"  Median VRP:     {r['median_vrp']:.6f}")
        print(f"  t-statistic:    {r['t_stat']:.3f}")
        print(f"  p-value:        {r['p_value']:.4f}")
        print(f"  % positive:     {r['pct_positive']*100:.1f}%")
        print(f"  Mean K_var:     {r['mean_k_var']:.6f}")
        print(f"  Mean RV_fwd:    {r['mean_rv_forward']:.6f}")
