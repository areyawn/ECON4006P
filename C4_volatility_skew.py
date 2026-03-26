import pandas as pd
import numpy as np
import warnings
from _config import research_parquet, research_dir, UNDERLYING

warnings.filterwarnings('ignore')

def compute_volatility_skew():
    """
    Computes daily Volatility Skew = (Put IV - Call IV) / ATM IV
    for the nearest valid expiry (>0 DTE) available at the first snapshot of the day.
    Saves the result to intermediate/01_research_tables/{UNDERLYING}_volatility_skew.parquet
    """
    print("Loading intraday research data...")
    res = pd.read_parquet(research_parquet())
    res['date'] = pd.to_datetime(res['date'])
    res['date_only'] = res['date'].dt.date
    
    # Take 1 snapshot per day (first of the day)
    print("Extracting first daily snapshots...")
    start_times = res.groupby('date_only')['datetime'].min().reset_index()
    first_snaps = pd.merge(res, start_times, on=['date_only', 'datetime'])
    
    skew = []
    dates = []
    
    total_days = len(first_snaps['date_only'].unique())
    print(f"Computing daily vol skew for {total_days} days...")
    
    for i, (d, grp) in enumerate(first_snaps.groupby('date_only')):
        expiries = sorted(pd.to_datetime(grp['expiry_date']).dt.date.unique())
        spot = grp['underlying_close'].iloc[0]
        atm = grp['atm_strike'].iloc[0]
        
        grp = grp[(grp['iv'].notna()) & (grp['iv'] > 0)].copy()
        
        if len(expiries) >= 1:
            # Find nearest working expiry (>0 DTE)
            valid_expiries = [e for e in expiries if (e - d).days > 0]
            if len(valid_expiries) > 0:
                nearest_exp = valid_expiries[0]
                chain = grp[pd.to_datetime(grp['expiry_date']).dt.date == nearest_exp]
                
                atm_iv = chain[chain['strike_price'] == atm]['iv'].mean()
                
                put_df = chain[chain['right'].str.upper() == 'PUT']
                call_df = chain[chain['right'].str.upper() == 'CALL']
                
                # OTM Put: strike < atm (closest to spot * 0.95)
                target_put = spot * 0.95
                if len(put_df[put_df['strike_price'] <= target_put]) > 0:
                    put_strike = put_df[put_df['strike_price'] <= target_put]['strike_price'].max()
                elif len(put_df[put_df['strike_price'] < atm]) > 0:
                    put_strike = put_df[put_df['strike_price'] < atm]['strike_price'].min()
                else:
                    put_strike = np.nan
                    
                # OTM Call: strike > atm (closest to spot * 1.05)
                target_call = spot * 1.05
                if len(call_df[call_df['strike_price'] >= target_call]) > 0:
                    call_strike = call_df[call_df['strike_price'] >= target_call]['strike_price'].min()
                elif len(call_df[call_df['strike_price'] > atm]) > 0:
                    call_strike = call_df[call_df['strike_price'] > atm]['strike_price'].max()
                else:
                    call_strike = np.nan
                
                put_iv = put_df[put_df['strike_price'] == put_strike]['iv'].mean() if pd.notna(put_strike) else np.nan
                call_iv = call_df[call_df['strike_price'] == call_strike]['iv'].mean() if pd.notna(call_strike) else np.nan
                
                if pd.notna(put_iv) and pd.notna(call_iv) and pd.notna(atm_iv) and atm_iv > 0:
                    s_val = (put_iv - call_iv) / atm_iv
                    skew.append(s_val)
                else:
                    skew.append(np.nan)
            else:
                skew.append(np.nan)
        else:
            skew.append(np.nan)
            
        dates.append(d)
        
        if (i+1) % 100 == 0:
            print(f"Processed {i+1}/{total_days} days...")
            
    struc_df = pd.DataFrame({
        'date': pd.to_datetime(dates),
        'vol_skew': skew
    })
    out_path = research_dir() / f"{UNDERLYING}_volatility_skew.parquet"
    struc_df.to_parquet(out_path, index=False)
    
    valid_count = struc_df['vol_skew'].notna().sum()
    print(f"\nVolatility Skew computation complete.")
    print(f"Computed skewed values for {valid_count}/{total_days} days.")
    print(f"Metrics: Mean={struc_df['vol_skew'].mean():.4f}, "
          f"Min={struc_df['vol_skew'].min():.4f}, Max={struc_df['vol_skew'].max():.4f}")
    print(f"Saved to: {out_path}")

if __name__ == "__main__":
    compute_volatility_skew()
