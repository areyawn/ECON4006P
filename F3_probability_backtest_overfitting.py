import sys
import os

# ─── Layer-Awareness Override ───
if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
    os.environ["UNDERLYING"] = sys.argv[1]

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations
from _config import BASE, manual_dir, UNDERLYING
import itertools
from scipy.special import comb
import math

def robustness_dir():
    d = BASE / "1_intermediate" / "04_robustness"
    d.mkdir(parents=True, exist_ok=True)
    return d

def calculate_pbo(returns_df, S=16, min_chunk_size=10):
    """
    Implements CSCV to calculate the Probability of Backtest Overfitting (PBO).
    
    Args:
        returns_df (pd.DataFrame): Time index, N columns representing different strategies/trials.
        S (int): Number of sub-samples to split the time series into. Must be an even number.
                 (Typically 10 or 16 depending on dataset length).
                 
    Returns:
        float: PBO probability.
        list: Logit values for the out-of-sample combinations.
    """
    if S % 2 != 0:
        raise ValueError("S must be an even number.")
    
    T, N = returns_df.shape
    if T < S * min_chunk_size:
        print(f"Warning: T ({T}) is small relative to S ({S}). Each split has < {min_chunk_size} observations.")
        # Downgrade S if necessary to maintain minimum chunk size
        S = max(2, (T // min_chunk_size) // 2 * 2) 
        print(f"Adjusted S to {S}")

    # 1. Chunk the dataframe
    chunk_size = T // S
    chunks = []
    for i in range(S):
        start_idx = i * chunk_size
        # The last chunk takes any remainder
        end_idx = T if i == S - 1 else (i + 1) * chunk_size
        chunks.append(returns_df.iloc[start_idx:end_idx])
    
    # We need combinations of S/2 chunks for the Training set (In-Sample)
    s_half = S // 2
    
    # Calculate total combinations to track progress
    total_combinations = math.comb(S, s_half)
    print(f"Total CSCV splits (S={S}, S/2={s_half}): {total_combinations} combinations.")
    
    # Maximum reasonable combinations before taking a random subset (to prevent memory/time explosion, though math.comb(16,8) is 12,870 which is fine).
    max_combos = 25000 
    
    chunk_indices = list(range(S))
    combos = list(itertools.combinations(chunk_indices, s_half))
    
    if len(combos) > max_combos:
        print(f"Truncating from {len(combos)} to {max_combos} combinations to save computation.")
        np.random.seed(42)
        idx = np.random.choice(len(combos), max_combos, replace=False)
        combos = [combos[i] for i in idx]
        
    logits = []
    
    # Optimization: Pre-calculate the mean performance of every strategy in every chunk
    # Because Sharpe is roughly mean/std, and chunking might break std, 
    # for pure additive metrics like cumulative return or simplified Sharpe, we can aggregate chunks.
    # To be precise, we should concat the chunks' raw returns and calculate Sharpe.
    
    optimal_is_idx = []
    
    for c, is_indices in enumerate(combos):
        if c > 0 and c % (len(combos) // 10) == 0:
            print(f"  Processed {c}/{len(combos)} splits...")
            
        oos_indices = tuple(i for i in chunk_indices if i not in is_indices)
        
        # Concat chunks for In-Sample
        is_df = pd.concat([chunks[i] for i in is_indices])
        # Concat chunks for Out-of-Sample
        oos_df = pd.concat([chunks[i] for i in oos_indices])
        
        # Performance metric: Annualized Sharpe Ratio
        # Assuming daily returns. 
        # is_std can be 0, handle it.
        is_mean = is_df.mean()
        is_std = is_df.std()
        # adding a small epsilon to std to avoid div zero
        is_sharpe = is_mean / (is_std + 1e-9) 
        
        # 1. Identify the optimal strategy In-Sample
        best_strategy_col = is_sharpe.idxmax()
        optimal_is_idx.append(best_strategy_col)
        
        # 2. Evaluate all strategies Out-of-Sample
        oos_mean = oos_df.mean()
        oos_std = oos_df.std()
        oos_sharpe = oos_mean / (oos_std + 1e-9)
        
        # Calculate Relative Rank (wc) of the IS-optimal strategy inside the OOS set
        # Rank from 1 (worst) to N (best)
        oos_ranks = oos_sharpe.rank(method='average')
        best_strat_oos_rank = oos_ranks[best_strategy_col]
        
        wc = best_strat_oos_rank / (N + 1)
        
        # Calculate Logit: ln(wc / (1-wc))
        # Logit < 0 means it ranked below median.
        # Clip to [epsilon, 1-epsilon] to prevent infinite logits at rank boundaries.
        wc = np.clip(wc, 1e-6, 1.0 - 1e-6)
        logit = np.log(wc / (1.0 - wc))
        logits.append(logit)
        
    logits = np.array(logits)
    
    # PBO is the probability that the logit < 0
    pbo = np.mean(logits < 0)
    
    return pbo, logits

def run_pbo_analysis(is_2d=False, safe_label=None):
    r_dir = robustness_dir()
    if is_2d and safe_label:
        matrix_path = r_dir / f"{UNDERLYING}_2d_sweep_{safe_label}_returns.parquet"
        plot_name = f"{UNDERLYING}_2d_sweep_{safe_label}_PBO_Plot.png"
    else:
        matrix_path = r_dir / f"{UNDERLYING}_sensitivity_results_returns.parquet"
        plot_name = f"{UNDERLYING}_sensitivity_PBO_Plot.png"

    if not matrix_path.exists():
        print(f"Error: Could not find returns matrix at {matrix_path}")
        print("Please run `F1_robustness_sensitivity.py` first to generate the daily returns matrix.")
        return

    print(f"Loading returns matrix from {matrix_path}...")
    df = pd.read_parquet(matrix_path)
    
    T, N = df.shape
    print(f"Dataset loaded. Time-series length (T) = {T} days. Number of strategy variants (N) = {N}.")
    
    if N < 2:
        print("Not enough strategy variants for CSCV calculation. Need at least 2.")
        return
        
    pbo, logits = calculate_pbo(df, S=16)
    
    print("\n" + "="*40)
    print("PROBABILITY OF BACKTEST OVERFITTING (PBO)")
    print("="*40)
    print(f"Calculated PBO: {pbo:.2%}")
    if pbo > 0.5:
        print("Interpretation: HIGH OVERFITTING RISK. Optimal IS strategies generally underperform OOS median.")
    else:
        print("Interpretation: Model appears robust. Optimal IS strategies carry predictive power OOS.")
    print("="*40)
    
    # Plot logit distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(logits, kde=True, bins=30, color='purple')
    plt.axvline(0, color='red', linestyle='--', linewidth=2, label='0 Threshold (Median)')
    plt.title(f"PBO Logit Distribution (PBO = {pbo:.1%})")
    plt.xlabel("Logit ($log \\frac{w_c}{1-w_c}$)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plot_path = r_dir / plot_name
    plt.savefig(plot_path)
    print(f"Saved plot to {plot_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="PBO Analysis")
    parser.add_argument("underlying", type=str, nargs='?', default=os.environ.get("UNDERLYING", "NIFTY"), help="Underlying (NIFTY, BANKNIFTY, etc.)")
    parser.add_argument("--2d", action="store_true", dest="is_2d", help="Run for 2D sweep")
    parser.add_argument("--label", type=str, default=None, help="Safe label for 2D sweep")
    args = parser.parse_args()
    
    if args.underlying:
        os.environ["UNDERLYING"] = args.underlying
    
    # Reload UNDERLYING from config after argparse might have changed it
    from _config import UNDERLYING
    
    run_pbo_analysis(is_2d=args.is_2d, safe_label=args.label)
