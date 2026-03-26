"""
SCRIPT 2b: ADD TRADING-DAY DTE TO RESEARCH TABLE

- Extracts NSE trading calendar from NIFTY spot data
- Maps each option row's date and expiry_date to trading-day indices
- Computes dte_trading = trading days between date and expiry
- Updates NIFTY_intraday_research.parquet with dte_trading column
"""

from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

# ====================== CONFIG ======================

from _config import (
    UNDERLYING,
    raw_spot_dir,
    research_dir,
    manual_dir,
    research_parquet,
    research_csv,
)

BASE_DIR = research_dir().parent.parent  # project base
RAW_SPOT_DIR = raw_spot_dir()
RESEARCH_DIR = research_dir()
MANUAL_DIR = manual_dir()
RESEARCH_PARQUET = research_parquet()
RESEARCH_UPDATED_PARQUET = research_parquet()
RESEARCH_UPDATED_CSV = research_csv()


def log(msg: str) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {msg}")


# ====================== TRADING CALENDAR ======================

def extract_trading_calendar(spot_dir: Path) -> pd.Series:
    """
    Extract sorted list of unique trading dates from spot data.
    Returns a pandas Series (sorted dates) with an integer index = trading day number.
    """
    csv_files = [f for f in spot_dir.iterdir() if f.suffix.lower() == ".csv"]
    if not csv_files:
        log(f"ERROR: No spot CSV found in {spot_dir}")
        raise SystemExit(1)
    if len(csv_files) > 1:
        log(f"WARNING: Multiple spot CSVs found, using first: {csv_files[0].name}")

    spot_path = csv_files[0]
    spot = pd.read_csv(spot_path)

    # Infer datetime column
    dt_candidates = [c for c in spot.columns if c.lower() in {"datetime", "timestamp", "time", "date"}]
    if not dt_candidates:
        log("ERROR: Could not find datetime column in spot file.")
        raise SystemExit(1)

    dt_col = dt_candidates[0]
    spot[dt_col] = pd.to_datetime(spot[dt_col], errors="coerce")
    spot = spot.dropna(subset=[dt_col])

    # Extract unique dates
    spot["date"] = spot[dt_col].dt.date
    trading_dates = sorted(spot["date"].unique())

    log(f"Extracted {len(trading_dates)} unique trading days from spot data.")
    return pd.Series(trading_dates, name="trading_date").reset_index(drop=True)


def compute_trading_dte(df: pd.DataFrame, trading_calendar: pd.Series) -> pd.DataFrame:
    """
    Map date and expiry_date to trading-day indices and compute dte_trading.
    """
    # Build a lookup dict: date -> trading_day_index
    date_to_idx = {d: i for i, d in enumerate(trading_calendar)}

    log("Mapping dates and expiries to trading-day indices...")

    # Ensure date and expiry_date are date objects (not datetime or string)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date

    # Map to indices
    df["_date_idx"] = df["date"].map(date_to_idx)
    df["_expiry_idx"] = df["expiry_date"].map(date_to_idx)

    # Handle cases where date or expiry not in calendar (e.g. future expiries or data issues)
    missing_date = df["_date_idx"].isna().sum()
    missing_expiry = df["_expiry_idx"].isna().sum()

    if missing_date > 0:
        log(f"WARNING: {missing_date} rows have dates not in trading calendar; setting dte_trading=NaN.")
    if missing_expiry > 0:
        log(f"WARNING: {missing_expiry} rows have expiries not in trading calendar; setting dte_trading=NaN.")

    # Compute trading-day DTE
    df["dte_trading"] = (df["_expiry_idx"] - df["_date_idx"]).astype("Int64")  # nullable int

    # Drop temp columns
    df = df.drop(columns=["_date_idx", "_expiry_idx"])

    log(f"dte_trading summary:\n{df['dte_trading'].describe()}")
    return df


# ====================== MAIN ======================

def main():
    log(f"=== {UNDERLYING}: ADD TRADING-DAY DTE ===")

    # 1) Extract trading calendar from spot
    log("Extracting NSE trading calendar from spot data...")
    trading_calendar = extract_trading_calendar(RAW_SPOT_DIR)

    # 2) Load research table
    log(f"Loading research data from {RESEARCH_PARQUET}")
    df = pd.read_parquet(RESEARCH_PARQUET)

    # 3) Compute trading-day DTE
    df = compute_trading_dte(df, trading_calendar)

    # 4) Save updated research table
    log(f"Saving updated research table with dte_trading to:\n  {RESEARCH_UPDATED_PARQUET}\n  {RESEARCH_UPDATED_CSV}")
    df.to_parquet(RESEARCH_UPDATED_PARQUET)
    df.to_csv(RESEARCH_UPDATED_CSV, index=False)

    log("=== SCRIPT 2b COMPLETE ===")


if __name__ == "__main__":
    main()