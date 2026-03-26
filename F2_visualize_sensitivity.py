import sys
import os

# ─── Layer-Awareness Override ───
if len(sys.argv) > 1:
    os.environ["UNDERLYING"] = sys.argv[1]

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

from _config import manual_dir, UNDERLYING
INPUT_FILE = manual_dir() / f"{UNDERLYING}_sensitivity_results.csv"
OUTPUT_DIR = Path(f"/Users/aryan/Desktop/Diss_Research/5_docs/output_images/sensitivity/{UNDERLYING}")

def clean_data(df):
    """Handle missing values and correct data types."""
    # Convert 'None' strings back to actual nan for plotting gaps properly
    df['value'] = df['value'].replace('None', np.nan)
    
    # We want to keep track of the original string representation for the x-axis labels
    df['value_str'] = df['value'].astype(str)
    
    # Attempt to convert to numeric for sorting, keeping strings where it fails (like times)
    def to_numeric_or_str(val):
        try:
            return float(val)
        except (ValueError, TypeError):
            return str(val)
            
    df['value_sortable'] = df['value'].apply(to_numeric_or_str)
    return df

def plot_parameter(df_param, param_name, param_label):
    """Generate a 3x3 grid plot for a specific parameter with advanced metrics."""
    
    # Sort the dataframe by the sortable value
    try:
        df_param = df_param.sort_values(by='value_sortable')
    except TypeError:
        df_param = df_param.sort_values(by='value_str')
        
    # Drop rows where total_pnl is NaN (failed runs)
    df_plot = df_param.dropna(subset=['total_pnl']).copy()
    
    if len(df_plot) == 0:
        print(f"Skipping {param_name} due to no valid data.")
        return

    # Create 3x3 grid
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    fig.suptitle(f'Sensitivity Analysis: {param_label} ({param_name})', fontsize=20, y=0.98)
    
    # Set seaborn style
    sns.set_theme(style="whitegrid")
    
    x = df_plot['value_str']
    
    # --- Row 1: Core Performance ---
    
    # 1. Net P&L
    ax = axes[0, 0]
    sns.barplot(x=x, y=df_plot['total_pnl'], ax=ax, color='steelblue')
    ax.set_title('Net P&L (INR)')
    ax.set_ylabel('Net P&L')
    ax.tick_params(axis='x', rotation=45)
    
    max_pnl_idx = df_plot['total_pnl'].argmax()
    ax.patches[max_pnl_idx].set_facecolor('forestgreen')
    if 'is_baseline' in df_plot.columns:
        baseline_rows = df_plot[df_plot['is_baseline'] == True]
        if not baseline_rows.empty:
            baseline_idx = df_plot.index.get_indexer(baseline_rows.index)[0]
            if baseline_idx != max_pnl_idx:
                ax.patches[baseline_idx].set_facecolor('darkorange')

    # 2. Sharpe Ratio
    ax = axes[0, 1]
    sns.barplot(x=x, y=df_plot['sharpe'], ax=ax, color='lightslategray')
    ax.set_title('Annualized Sharpe Ratio')
    ax.set_ylabel('Sharpe')
    ax.tick_params(axis='x', rotation=45)
    if not df_plot['sharpe'].isna().all():
        max_sharpe_idx = df_plot['sharpe'].argmax()
        ax.patches[max_sharpe_idx].set_facecolor('forestgreen')
        if 'is_baseline' in df_plot.columns:
            baseline_rows = df_plot[df_plot['is_baseline'] == True]
            if not baseline_rows.empty:
                baseline_idx = df_plot.index.get_indexer(baseline_rows.index)[0]
                if baseline_idx != max_sharpe_idx:
                    ax.patches[baseline_idx].set_facecolor('darkorange')

    # 3. Sharpe P-Value
    ax = axes[0, 2]
    p_vals = df_plot['p_value'] if 'p_value' in df_plot.columns else pd.Series([np.nan]*len(df_plot))
    sns.barplot(x=x, y=p_vals, ax=ax, color='tan')
    ax.set_title('Sharpe P-Value (Significance)')
    ax.set_ylabel('P-Value')
    ax.axhline(0.05, ls='--', color='red', alpha=0.5, label='5% Threshold')
    ax.tick_params(axis='x', rotation=45)
    
    # --- Row 2: Advanced Risk Metrics ---
    
    # 4. Sortino Ratio
    ax = axes[1, 0]
    sortino = df_plot['sortino'] if 'sortino' in df_plot.columns else pd.Series([np.nan]*len(df_plot))
    sns.barplot(x=x, y=sortino, ax=ax, color='cadetblue')
    ax.set_title('Sortino Ratio (Downside Risk)')
    ax.set_ylabel('Sortino')
    ax.tick_params(axis='x', rotation=45)
    if not sortino.isna().all():
        ax.patches[sortino.argmax()].set_facecolor('forestgreen')

    # 5. Calmar Ratio
    ax = axes[1, 1]
    calmar = df_plot['calmar'] if 'calmar' in df_plot.columns else pd.Series([np.nan]*len(df_plot))
    sns.barplot(x=x, y=calmar, ax=ax, color='darkkhaki')
    ax.set_title('Calmar Ratio (Ret/DD)')
    ax.set_ylabel('Calmar')
    ax.tick_params(axis='x', rotation=45)
    if not calmar.isna().all():
        ax.patches[calmar.argmax()].set_facecolor('forestgreen')

    # 6. Deflated Sharpe Ratio (DSR)
    ax = axes[1, 2]
    dsr = df_plot['deflated_sharpe'] if 'deflated_sharpe' in df_plot.columns else pd.Series([np.nan]*len(df_plot))
    sns.barplot(x=x, y=dsr, ax=ax, color='plum')
    ax.set_title('Deflated Sharpe (Selection Bias Corr)')
    ax.set_ylabel('DSR Prob')
    ax.axhline(0.95, ls='--', color='green', alpha=0.5, label='95% Conf')
    ax.tick_params(axis='x', rotation=45)
    if not dsr.isna().all():
        ax.patches[dsr.argmax()].set_facecolor('forestgreen')

    # --- Row 3: Robustness & Trading Stats ---

    # 7. Win Rate
    ax = axes[2, 0]
    win_rate = df_plot['win_rate'] if 'win_rate' in df_plot.columns else pd.Series([np.nan] * len(df_plot))
    if not win_rate.isna().all():
        sns.lineplot(x=x, y=win_rate, ax=ax, marker='o', linewidth=2, color='purple')
    ax.set_title('Win Rate (%)')
    ax.set_ylabel('Win Rate (%)')
    ax.tick_params(axis='x', rotation=45)

    # 8. Max Drawdown
    ax = axes[2, 1]
    if 'max_drawdown' in df_plot.columns:
        dd_vals = df_plot['max_drawdown'].abs()
        ax.set_title('Max Drawdown (Absolute INR)')
    elif 'max_dd_pct' in df_plot.columns:
        dd_vals = df_plot['max_dd_pct'] * 100
        ax.set_title('Max Drawdown (%)')
    else:
        dd_vals = pd.Series([np.nan] * len(df_plot))
        ax.set_title('Max Drawdown')
        
    sns.barplot(x=x, y=dd_vals, ax=ax, color='indianred')
    ax.set_ylabel('Drawdown')
    ax.tick_params(axis='x', rotation=45)
    if not dd_vals.isna().all():
        ax.patches[dd_vals.argmin()].set_facecolor('forestgreen')

    # 9. Total Trades
    ax = axes[2, 2]
    sns.barplot(x=x, y=df_plot['total_trades'], ax=ax, color='gray')
    ax.set_title('Total Trades Executed')
    ax.set_ylabel('Trade Count')
    ax.tick_params(axis='x', rotation=45)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Add legend manually to figure
    import matplotlib.patches as mpatches
    green_patch = mpatches.Patch(color='forestgreen', label='Best Metric Value')
    orange_patch = mpatches.Patch(color='darkorange', label='Baseline')
    fig.legend(handles=[green_patch, orange_patch], loc='lower center', ncol=2, bbox_to_anchor=(0.5, 0.01))
    
    # Save Plot
    safe_param_name = param_name.replace('/', '_')
    out_path = OUTPUT_DIR / f"param_{safe_param_name}_advanced.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path.name}")

def main():
    if not OUTPUT_DIR.exists():
        OUTPUT_DIR.mkdir(parents=True)
        
    print(f"Loading data from {INPUT_FILE}...")
    if not INPUT_FILE.exists():
        print(f"Error: {INPUT_FILE} not found.")
        return
        
    df = pd.read_csv(INPUT_FILE)
    df = clean_data(df)
    
    param_names = df['param'].unique()
    print(f"Found {len(param_names)} parameters. Generating advanced plots...")
    
    for param_name in param_names:
        df_param = df[df['param'] == param_name]
        param_label = df_param['label'].iloc[0] if 'label' in df_param.columns else param_name
        plot_parameter(df_param, param_name, param_label)
        
    print("\nAll advanced visualizations generated successfully.")

if __name__ == "__main__":
    main()
