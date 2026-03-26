import sys
import os
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
import numpy as np
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# ─── Layer-Awareness Override ───
if len(sys.argv) > 1:
    os.environ["UNDERLYING"] = sys.argv[1]

# Add current dir to sys.path for cleaner imports in child processes
_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.append(str(_DIR))

import D_backtest_engine as bt
from _config import (
    BASE,
    PARAMS,
    pairs_no_convergence_parquet,
    research_parquet,
    backtest_dir,
    manual_dir,
    volatility_table_parquet,
    UNDERLYING
)

def robustness_dir():
    d = BASE / "1_intermediate" / "04_robustness"
    d.mkdir(parents=True, exist_ok=True)
    return d

INPUT_FILE    = pairs_no_convergence_parquet()
RESEARCH_FILE = research_parquet()
OUTPUT_DIR    = backtest_dir()

# ── Global Storage for Workers ───────────────────────────────────────────────
# These will be populated in the initializer to avoid pickling overhead.
_DATA_CACHE = {}

def init_worker(data_bundle):
    """Populates global cache in child process."""
    global _DATA_CACHE
    _DATA_CACHE = data_bundle
    # Pre-group data for speed
    df = data_bundle['df']
    res = data_bundle['research_df']
    df["_dk"] = df["date"].dt.date
    res["_dk"] = res["date"].dt.date
    _DATA_CACHE['day_groups_conv'] = {d: g for d, g in df.groupby("_dk")}
    _DATA_CACHE['day_groups_res']  = {d: g for d, g in res.groupby("_dk")}

def bt_worker(params, label, p_name, v):
    """Worker task for a single backtest run."""
    try:
        t0 = time.time()
        # Call the engine's backtest function with pre-loaded data
        trades, dstats = bt.run_backtest_short(
            _DATA_CACHE['day_groups_conv'], 
            params, 
            _DATA_CACHE['day_groups_res'],
            iv_lookup=_DATA_CACHE['iv_lookup'], 
            vol_df=_DATA_CACHE['vol_df'],
            garch_df=_DATA_CACHE['garch_df'],
            har_df=_DATA_CACHE['har_df'],
            hmm_df=_DATA_CACHE['hmm_df'],
            var_swap_df=_DATA_CACHE['var_swap_df'],
            svi_df=_DATA_CACHE['svi_df'],
            vol_skew_df=_DATA_CACHE['vol_skew_df']
        )
        m, ret_series = metrics_from_trades(trades, dstats, params)
        runtime = round(time.time() - t0, 1)
        res_dict = {**m, "label": label, "param": p_name, "value": str(v), "runtime_s": runtime}
        return res_dict, ret_series
    except Exception as e:
        print(f"Error in worker ({p_name}={v}): {e}")
        import traceback
        traceback.print_exc()
        return None

# ── Metrics helper ───────────────────────────────────────────────────────────
def metrics_from_trades(trades, daily_stats=None, params=None):
    starting_cap = (params or PARAMS).get("starting_capital", 50_000_000)
    if not trades:
        return {"total_trades": 0, "total_pnl": 0, "sharpe": 0, "sortino": 0, "max_dd_pct": 0}, pd.Series(dtype=float)

    df = pd.DataFrame([t.to_dict() for t in trades])
    total_pnl = df["pnl_net"].sum()

    if daily_stats:
        daily_df = pd.DataFrame(daily_stats)
        if "date" in daily_df.columns:
            daily_df["date"] = pd.to_datetime(daily_df["date"])
            daily_df = daily_df.set_index("date")
        
        if (params or PARAMS).get("compounding_enabled", True) and "account_value" in daily_df.columns:
            prev_eq  = daily_df["account_value"].shift(1).fillna(starting_cap)
            daily_ret = daily_df["pnl"] / prev_eq
            eq_curve  = daily_df["account_value"]
            peak      = eq_curve.cummax()
            max_dd_pct = abs(((eq_curve - peak) / peak).min())
        else:
            daily_ret  = daily_df["pnl"] / starting_cap
            max_dd_pct = 0.0

        std_ret  = daily_ret.std()
        sharpe   = (daily_ret.mean() / std_ret   * np.sqrt(252)) if std_ret > 0 else 0
        downside_std = np.sqrt(np.mean(np.minimum(daily_ret, 0)**2))
        sortino  = (daily_ret.mean() / downside_std * np.sqrt(252)) if downside_std > 0 else 0
    else:
        sharpe = sortino = max_dd_pct = 0
        daily_ret = pd.Series(dtype=float)

    win_rate = (df["pnl_net"] > 0).mean() * 100 if len(df) > 0 else 0
    
    # Calmar ratio
    calmar = (daily_ret.mean() * 252) / max_dd_pct if max_dd_pct > 0 else 0

    return {
        "total_trades": len(df),
        "total_pnl":    total_pnl,
        "win_rate":     win_rate,
        "sharpe":       sharpe,
        "sortino":      sortino,
        "max_dd_pct":   max_dd_pct,
        "calmar":       calmar,
    }, daily_ret


# ── Sensitivity sweep definitions ────────────────────────────────────────────
SWEEPS = [
    # Format: ("Label", "param_key", [value1, value2, ...])
    ("Profit Target %",      "profit_target_pct",      [25, 37.5, 50, 62.5, 75]),
    ("Stop Loss %",          "stop_loss_pct",          [50, 75, 100, 125, 150]),
    ("Entry End Time",       "entry_end_time",         ["11:00:00", "12:00:00", "13:00:00", "14:00:00"]),
    ("DTE Max",              "dte_max",                [1, 3, 5, 7]),
    ("IV/RV Ratio Min",      "iv_rv_ratio_threshold",  [1.0, 1.1, 1.2, 1.3, 1.4]),
]

_2D_SWEEPS = [
    # Format: (label, param1, values1, param2, values2)
    ("Sharpe(PT, SL)",
      "profit_target_pct", [25.0, 37.5, 50.0, 62.5, 75.0],
      "stop_loss_pct",     [50.0, 75.0, 100.0, 125.0, 150.0]),
]

def run_sensitivity():
    active = [(l, p, v) for l, p, v in SWEEPS]
    if not active:
        print("No sweeps are active. Uncomment lines in SWEEPS to run a test.")
        return

    print("Loading all shared data once...")
    data_bundle = bt.load_all_shared_data(PARAMS)
    
    # Checkpointing load
    r_dir = robustness_dir()
    csv_path = r_dir / f"{UNDERLYING}_sensitivity_results_summary.csv"
    ret_path = r_dir / f"{UNDERLYING}_sensitivity_results_returns.parquet"
    completed = set()
    if csv_path.exists():
        try:
            old_df = pd.read_csv(csv_path)
            if not old_df.empty and 'param' in old_df.columns and 'value' in old_df.columns:
                for _, row in old_df.iterrows():
                    completed.add(f"{row['param']}={row['value']}")
            print(f"Found {len(completed)} completed runs in checkpoint file.")
        except Exception:
            pass
            
    # Load existing returns if present
    ret_series_list = {}
    if ret_path.exists():
        try:
            old_returns_df = pd.read_parquet(ret_path)
            for col in old_returns_df.columns:
                ret_series_list[col] = old_returns_df[col]
        except Exception:
            pass

    max_workers = 2
    print(f"Starting Parallel Sweep with {max_workers} workers...")

    results = []
    with ProcessPoolExecutor(max_workers=max_workers, initializer=init_worker, initargs=(data_bundle,)) as executor:
        futures = []
        for lbl, p_name, vals in active:
            for v in vals:
                p = {**PARAMS, p_name: v}
                task_key = f"{p_name}={v}"
                if task_key in completed:
                    continue
                futures.append(executor.submit(bt_worker, p, lbl, p_name, v))
        
        for future in as_completed(futures):
            res_tuple = future.result()
            if res_tuple:
                res, ret_series = res_tuple
                
                # capture the returns for PBO
                col_name = f"{res['param']}={res['value']}"
                ret_series.name = col_name
                ret_series_list[col_name] = ret_series
                
                results.append(res)
                print(f"  {res['param']}={res['value']:15s} → trades={res['total_trades']:5d}  "
                      f"P&L={res['total_pnl']:>14,.0f}  Sharpe={res['sharpe']:.2f}")
                
                # Immediately save to checkpoint
                res_df = pd.DataFrame([res])
                if not csv_path.exists():
                    res_df.to_csv(csv_path, index=False)
                else:
                    res_df.to_csv(csv_path, mode='a', header=False, index=False)

        # Save all returns at the end (since columns can grow dynamically)
        if ret_series_list:
            returns_df = pd.DataFrame(ret_series_list)
            # align to datetime index just in case
            returns_df.index = pd.to_datetime(returns_df.index)
            returns_df.to_parquet(ret_path)

    print(f"\nSaved sweep summary to {csv_path}")
    print(f"Saved sweep returns matrix to {ret_path}")

def run_2d_sweep():
    if not _2D_SWEEPS: return
    
    print("\nLoading data for 2D sweeps...")
    data_bundle = bt.load_all_shared_data(PARAMS)
    
    safe_label = _2D_SWEEPS[0][0].replace(" ", "_").replace("(", "").replace(")", "").replace(",", "")
    r_dir = robustness_dir()
    csv_path = r_dir / f"{UNDERLYING}_2d_sweep_{safe_label}_summary.csv"
    ret_path = r_dir / f"{UNDERLYING}_2d_sweep_{safe_label}_returns.parquet"
    
    # Checkpointing
    completed = set()
    if csv_path.exists():
        try:
            # First try reading it as pandas df
            old_df = pd.read_csv(csv_path)
            if not old_df.empty and 'value1' in old_df.columns and 'value2' in old_df.columns:
                for _, row in old_df.iterrows():
                    completed.add(f"{row['value1']}_vs_{row['value2']}")
            print(f"Found {len(completed)} already completed runs in checkpoint file. Skipping them.")
        except Exception as e:
            print(f"Error reading checkpoint: {e}")

    # Load existing returns if present
    ret_series_list = {}
    if ret_path.exists():
        try:
            old_returns_df = pd.read_parquet(ret_path)
            for col in old_returns_df.columns:
                ret_series_list[col] = old_returns_df[col]
        except Exception:
            pass

    max_workers = 2
    results = []
    
    for label, param1, vals1, param2, vals2 in _2D_SWEEPS:
        print(f"\nEvaluating 2D Surface: {label}")
        with ProcessPoolExecutor(max_workers=max_workers, initializer=init_worker, initargs=(data_bundle,)) as executor:
            futures = []
            for v1 in vals1:
                for v2 in vals2:
                    p = {**PARAMS, param1: v1, param2: v2}
                    val_str = f"{v1}_vs_{v2}"
                    if val_str in completed:
                        continue
                        
                    futures.append(executor.submit(bt_worker, p, label, f"{param1}_vs_{param2}", val_str))
            
            for future in as_completed(futures):
                res_tuple = future.result()
                if res_tuple:
                    res, ret_series = res_tuple
                    
                    # Parse back the 2D values for the result table
                    vals = str(res['value']).split('_vs_')
                    res['param1'] = param1
                    res['value1'] = vals[0]
                    res['param2'] = param2
                    res['value2'] = vals[1]
                    
                    # Store returns explicitly for PBO
                    col_name = f"{vals[0]}_vs_{vals[1]}"
                    ret_series.name = col_name
                    ret_series_list[col_name] = ret_series
                    
                    results.append(res)
                    print(f"  {vals[0]}, {vals[1]} → Sharpe={res['sharpe']:.2f}")
                    
                    # Immediately save to checkpoint
                    res_df = pd.DataFrame([res])
                    if not csv_path.exists():
                        res_df.to_csv(csv_path, index=False)
                    else:
                        res_df.to_csv(csv_path, mode='a', header=False, index=False)

            # Save all returns at the end
            if ret_series_list:
                returns_df = pd.DataFrame(ret_series_list)
                returns_df.index = pd.to_datetime(returns_df.index)
                returns_df.to_parquet(ret_path)

    print(f"Tracking 2D summary continuously at {csv_path}")
    print(f"Tracking 2D returns continuously at {ret_path}")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    # To run 1D sensitivity:
    run_sensitivity()
    
    # To run 2D surface:
    #run_2d_sweep()
