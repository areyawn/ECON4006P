import sys
import os

# ─── Layer-Awareness Override ───
if len(sys.argv) > 1:
    os.environ["UNDERLYING"] = sys.argv[1]

import pandas as pd
import numpy as np
from pathlib import Path

# Paths
BASE_DIR = Path("/Users/aryan/Desktop/Diss_Research")
from _config import trades_short_parquet

# Allow sys.argv[2] to override the trades file
if len(sys.argv) > 2:
    TRADES_FILE = Path(sys.argv[2])
else:
    TRADES_FILE = trades_short_parquet()
VIX_FILE = BASE_DIR / "0_raw_data" / "INDIA_VIX" / "india_vix_daily.csv"

def _apply_date_cutoff(df, date_col="entry_date"):
    """Truncate BANKNIFTY/FINNIFTY data at SEBI structural break (2024-11-19)."""
    from _config import get_backtest_end_date
    end = get_backtest_end_date()
    if end is None or df is None:
        return df
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    return df[df[date_col].dt.date <= end]


def load_data():
    if not TRADES_FILE.exists():
        print(f"Error: {TRADES_FILE} not found.")
        return None, None
    
    trades = pd.read_parquet(TRADES_FILE)
    
    # Ensure datetimes
    for col in ['entry_datetime', 'exit_datetime', 'entry_date']:
        if col in trades.columns:
            trades[col] = pd.to_datetime(trades[col])
            
    trades = _apply_date_cutoff(trades)
    
    vix = None
    if VIX_FILE.exists():
        vix = pd.read_csv(VIX_FILE)
        vix['date'] = pd.to_datetime(vix['date']).dt.date
        
    return trades, vix

def analyze_heavy_losses(trades, vix=None):
    print(f"Total Trades: {len(trades)}")
    
    # Merge VIX if available
    if vix is not None and 'entry_date' in trades.columns:
        trades['date_only'] = trades['entry_date'].dt.date
        trades = trades.merge(vix[['date', 'close']].rename(columns={'close': 'india_vix'}), left_on='date_only', right_on='date', how='left')
        trades.drop(columns=['date_only', 'date'], inplace=True, errors='ignore')
    
    # Calculate True P&L Percentage (Net P&L / Margin Used)
    if 'margin_used' in trades.columns and 'pnl_net' in trades.columns:
        trades['pnl_pct_true'] = trades['pnl_net'] / trades['margin_used'].replace(0, np.nan)
    elif 'pnl_pct' in trades.columns:
        trades['pnl_pct_true'] = trades['pnl_pct']
    else:
        print("Missing P&L information.")
        return
        
    # Isolate Heavy Losses (< -15%)
    heavy_losses = trades[trades['pnl_pct_true'] <= -0.15].copy()
    num_heavy_losses = len(heavy_losses)
    
    print(f"\n--- HEAVY LOSS DIAGNOSIS (< -15%) ---")
    print(f"Heavy Loss Trades: {num_heavy_losses} ({(num_heavy_losses / len(trades)) * 100:.2f}%)")
    
    if num_heavy_losses == 0:
        print("No heavy losses found matching criteria.")
        return
        
    normal_trades = trades[trades['pnl_pct_true'] > -0.15]
    
    # 1. Exit Reason Distribution
    print("\n1. Exit Reasons for Heavy Losses:")
    print(heavy_losses['exit_reason'].value_counts(normalize=True).apply(lambda x: f"{x*100:.1f}%"))
    
    # 2. Time of Day (Entry)
    heavy_losses['entry_hour'] = heavy_losses['entry_datetime'].dt.hour
    normal_trades['entry_hour'] = normal_trades['entry_datetime'].dt.hour
    
    print("\n2. Entry Hour Distribution (Heavy Losses vs Normal):")
    hl_hour = heavy_losses['entry_hour'].value_counts(normalize=True).sort_index()
    norm_hour = normal_trades['entry_hour'].value_counts(normalize=True).sort_index()
    hour_df = pd.DataFrame({'Heavy Loss %': hl_hour * 100, 'Normal %': norm_hour * 100}).fillna(0)
    print(hour_df.round(1))
    
    # 3. DTE
    if 'entry_DTE' in trades.columns:
        print("\n3. DTE Distribution:")
        print(heavy_losses['entry_DTE'].value_counts(normalize=True).sort_index().apply(lambda x: f"{x*100:.1f}%"))
    elif 'DTE' in trades.columns:
        print("\n3. DTE Distribution:")
        print(heavy_losses['DTE'].value_counts(normalize=True).sort_index().apply(lambda x: f"{x*100:.1f}%"))
    
    # 4. Volatility Regimes
    print("\n4. Volatility Regimes at Entry (Heavy vs Normal):")
    vol_metrics = ['india_vix', 'entry_call_iv', 'entry_put_iv']
    for m in vol_metrics:
        if m in trades.columns:
            hl_mean = heavy_losses[m].mean()
            norm_mean = normal_trades[m].mean()
            print(f"  {m}: Heavy = {hl_mean:.2f} | Normal = {norm_mean:.2f}")

    # 4b. HMM Regime Distribution
    if "hmm_regime_daily" in trades.columns:
        print("\n4b. HMM Regime Distribution (Heavy vs Normal):")
        for label, subset in [("Heavy", heavy_losses), ("Normal", normal_trades)]:
            dist = subset["hmm_regime_daily"].value_counts(normalize=True)
            print(f"  {label}: {dist.to_dict()}")
            
    # 5. Greeks at Entry
    print("\n5. Greeks at Entry (Heavy vs Normal):")
    greeks = ['entry_gamma_pair', 'entry_theta_pair', 'entry_delta_pair']
    for g in greeks:
        if g in trades.columns:
            hl_mean = heavy_losses[g].mean()
            norm_mean = normal_trades[g].mean()
            print(f"  {g}: Heavy = {hl_mean:.4f} | Normal = {norm_mean:.4f}")
            
    # 6. Premium at Entry
    print("\n6. Premium at Entry (Heavy vs Normal):")
    prem_metrics = ['entry_call_price', 'entry_put_price']
    for p in prem_metrics:
        if p in trades.columns:
            hl_mean = heavy_losses[p].mean()
            norm_mean = normal_trades[p].mean()
            print(f"  {p}: Heavy = {hl_mean:.4f} | Normal = {norm_mean:.4f}")
            
    # 6.5. IV vs RV
    if 'entry_call_iv' in trades.columns and 'entry_put_iv' in trades.columns:
        heavy_losses['avg_iv'] = (heavy_losses['entry_call_iv'] + heavy_losses['entry_put_iv']) / 2
        normal_trades['avg_iv'] = (normal_trades['entry_call_iv'] + normal_trades['entry_put_iv']) / 2
        print("\n6.5 Implied Volatility (Avg Call/Put IV):")
        print(f"  Heavy: {heavy_losses['avg_iv'].mean():.4f} | Normal: {normal_trades['avg_iv'].mean():.4f}")
            
    # 6b. Day of Week
    print("\n6b. Day of Week Distribution (Entry):")
    heavy_losses['dow'] = heavy_losses['entry_datetime'].dt.day_name()
    normal_trades['dow'] = normal_trades['entry_datetime'].dt.day_name()
    hl_dow = heavy_losses['dow'].value_counts(normalize=True)
    norm_dow = normal_trades['dow'].value_counts(normalize=True)
    dow_df = pd.DataFrame({'Heavy Loss %': hl_dow * 100, 'Normal %': norm_dow * 100}).fillna(0)
    print(dow_df.round(1))

    # 7. Holding Time
    heavy_losses['holding_mins'] = (heavy_losses['exit_datetime'] - heavy_losses['entry_datetime']).dt.total_seconds() / 60
    normal_trades['holding_mins'] = (normal_trades['exit_datetime'] - normal_trades['entry_datetime']).dt.total_seconds() / 60
    
    print("\n7. Holding Time (Minutes):")
    print(f"  Heavy: Mean = {heavy_losses['holding_mins'].mean():.1f}, Median = {heavy_losses['holding_mins'].median():.1f}")
    print(f"  Normal: Mean = {normal_trades['holding_mins'].mean():.1f}, Median = {normal_trades['holding_mins'].median():.1f}")
    
    # Identify worst consecutive days
    heavy_losses['date_only'] = heavy_losses['entry_datetime'].dt.date
    worst_days = heavy_losses.groupby('date_only')['pnl_net'].sum().sort_values().head(5)
    print("\n8. Top 5 Worst Days for Heavy Losses (Deep Dive):")
    for date, pnl in worst_days.items():
        day_trades = heavy_losses[heavy_losses['date_only'] == date]
        count = len(day_trades)
        print(f"\n  --- {date} ---")
        print(f"  Total Day Loss: ₹{pnl:,.0f} ({count} severe trades)")
        print(f"  Exit Reasons: {day_trades['exit_reason'].value_counts().to_dict()}")
        
        # Check spot movement
        if 'underlying_entry' in day_trades.columns and 'underlying_exit' in day_trades.columns:
            move_pct = (day_trades['underlying_exit'] - day_trades['underlying_entry']) / day_trades['underlying_entry']
            print(f"  Avg Spot Move during hold: {move_pct.mean()*100:.2f}% (Max: {move_pct.abs().max()*100:.2f}%)")
            
        print(f"  Avg Hold Time: {day_trades['holding_mins'].mean():.1f} mins")
        if 'DTE' in day_trades.columns:
            print(f"  DTEs hit: {day_trades['DTE'].unique().tolist()}")
        if 'india_vix' in day_trades.columns:
            print(f"  India VIX: {day_trades['india_vix'].iloc[0]:.2f}")

if __name__ == "__main__":
    t, v = load_data()
    if t is not None:
        analyze_heavy_losses(t, v)
