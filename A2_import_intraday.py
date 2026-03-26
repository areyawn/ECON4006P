"""
SCRIPT 1: GENERIC INTRADAY IMPORT & PANEL CONSTRUCTION

- Reads all intraday option CSVs for a given underlying (e.g. NIFTY)
- Reads corresponding spot 1-min CSV
- Standardises columns and types
- Merges spot price into option rows
- Outputs a unified intraday panel as Parquet (main) + CSV (for manual checks)
"""

import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np


# ====================== CONFIG ======================

from _config import (
    BASE,
    UNDERLYING,
    raw_options_dir,
    raw_spot_dir,
    research_dir,
    manual_dir,
    panel_parquet,
    panel_csv,
)

BASE_DIR = BASE
RAW_OPTIONS_DIR = raw_options_dir()
RAW_SPOT_DIR = raw_spot_dir()
INTERMEDIATE_DIR = research_dir()
MANUAL_DIR = manual_dir()
PANEL_PARQUET = panel_parquet()
PANEL_CSV = panel_csv()

INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
MANUAL_DIR.mkdir(parents=True, exist_ok=True)

# Expected raw option columns (as in old script)
EXPECTED_OPTION_COLS = {
    "close", "datetime", "exchange_code", "expiry_date",
    "high", "low", "open", "open_interest", "product_type",
    "right", "stock_code", "strike_price", "volume",
}

UNDERLYING_SYMBOL = UNDERLYING  # for stock_code filter


# ====================== LOGGING ======================

def log(msg: str) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {msg}")


# ====================== HELPERS ======================

def read_all_option_files(raw_dir: Path) -> pd.DataFrame:
    """Read and stack all intraday option CSVs in raw_dir."""
    if not raw_dir.is_dir():
        log(f"ERROR: Raw options directory not found: {raw_dir}")
        raise SystemExit(1)

    files = [f for f in os.listdir(raw_dir) if f.lower().endswith(".csv")]
    if not files:
        log(f"ERROR: No CSV files found in {raw_dir}")
        raise SystemExit(1)

    all_frames = []
    for fname in files:
        fpath = raw_dir / fname
        try:
            df = pd.read_csv(fpath)
        except Exception as e:
            log(f"WARNING: Failed to read {fname}: {e}")
            continue

        missing = EXPECTED_OPTION_COLS - set(df.columns)
        if missing:
            log(f"WARNING: {fname} missing columns: {missing}. Skipping.")
            continue

        df["source_file"] = fname
        all_frames.append(df)

    if not all_frames:
        log("ERROR: No valid option files after filtering.")
        raise SystemExit(1)

    full_df = pd.concat(all_frames, ignore_index=True)
    log(f"Loaded {len(all_frames)} option files, total rows: {len(full_df):,}")
    return full_df


def clean_option_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning and standardisation for option data."""
    # Ensure correct underlying depending on Breeze codes
    valid_codes = [UNDERLYING]
    if UNDERLYING == "BANKNIFTY":
        valid_codes.extend(["CNXBAN", "BANKNIFTY"])
    elif UNDERLYING == "FINNIFTY":
        valid_codes.extend(["NIFFIN", "FINNIFTY"])
        
    df = df[df["stock_code"].isin(valid_codes)].copy()

    # Parse datetime & expiry_date
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    
    # Let pandas infer the format since legacy NIFTY data uses %d-%b-%Y and new data uses YYYY-MM-DD
    df["expiry_date"] = pd.to_datetime(
        df["expiry_date"], errors="coerce"
    )

    df = df.dropna(subset=["datetime", "expiry_date", "close", "strike_price"])
    df = df.sort_values("datetime").reset_index(drop=True)

    # Date/time components
    df["date"] = df["datetime"].dt.date
    df["time"] = df["datetime"].dt.time

    # Numeric coercion
    numeric_cols = ["close", "high", "low", "open",
                    "open_interest", "strike_price", "volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["close", "strike_price"])

    # Days to expiry (calendar days for now)
    df["days_to_expiry"] = (
        df["expiry_date"] - pd.to_datetime(df["date"])
    ).dt.days

    # Drop already-expired or crazy negative DTE
    df = df[df["days_to_expiry"] >= 0]

    # Keep a broad DTE window for now (e.g. <= 30) – we’ll filter later in backtests
    df = df[df["days_to_expiry"] <= 30]

    # Add underlying name
    df["underlying"] = UNDERLYING
    
    # Standardize option type casing
    if "right" in df.columns:
        df["right"] = df["right"].astype(str).str.upper()

    return df


def load_spot_series(spot_dir: Path) -> pd.DataFrame:
    """
    Load NIFTY 1-min spot series from a single CSV in spot_dir.

    Expected: one CSV with at least a datetime-like column and 'close' price.
    """
    csv_files = [f for f in os.listdir(spot_dir) if f.lower().endswith(".csv")]
    if not csv_files:
        log(f"ERROR: No spot CSV found in {spot_dir}")
        raise SystemExit(1)
    if len(csv_files) > 1:
        log(f"WARNING: Multiple spot CSVs found in {spot_dir}, using first: {csv_files[0]}")

    spot_path = spot_dir / csv_files[0]
    spot = pd.read_csv(spot_path)

    # Infer datetime column
    dt_candidates = [c for c in spot.columns
                     if c.lower() in {"datetime", "timestamp", "time", "date"}]
    if not dt_candidates:
        log("ERROR: Could not find datetime column in spot file.")
        raise SystemExit(1)

    dt_col = dt_candidates[0]
    spot[dt_col] = pd.to_datetime(spot[dt_col], errors="coerce")
    spot = spot.dropna(subset=[dt_col])

    # Standardise to 'timestamp', 'date', 'time'
    spot["timestamp"] = spot[dt_col]
    spot["date"] = spot["timestamp"].dt.date
    spot["time"] = spot["timestamp"].dt.time

    if "close" not in spot.columns:
        log("ERROR: Spot file missing 'close' column.")
        raise SystemExit(1)

    spot = spot[["timestamp", "date", "time", "close"]].rename(
        columns={"close": "underlying_close"}
    )

    log(f"Loaded spot series: {len(spot):,} 1-min observations.")
    return spot


def attach_underlying_price(options_df: pd.DataFrame,
                            spot_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge intraday underlying_close onto option rows by matching on datetime.

    Assumes options_df['datetime'] is 1-min aligned with spot_df['timestamp'].
    """
    # standardise naming
    spot = spot_df.rename(columns={"timestamp": "datetime"})
    merged = options_df.merge(
        spot[["datetime", "underlying_close"]],
        on="datetime",
        how="left",
    )

    missing = merged["underlying_close"].isna().sum()
    if missing > 0:
        log(f"WARNING: {missing} option rows missing underlying_close after intraday merge.")
        merged = merged.dropna(subset=["underlying_close"])

    return merged


# ====================== MAIN ======================

def main():
    log(f"=== {UNDERLYING} INTRADAY IMPORT & PANEL CONSTRUCTION ===")

    # 1) Read all option files
    opt_raw = read_all_option_files(RAW_OPTIONS_DIR)

    # 2) Clean / standardise
    log("Cleaning and standardising option data...")
    opt_clean = clean_option_panel(opt_raw)
    log(f"After cleaning: {len(opt_clean):,} rows")

    # 3) Load spot 1-min series
    log(f"Loading {UNDERLYING} spot 1-min series...")
    spot = load_spot_series(RAW_SPOT_DIR)

    # 4) Attach underlying intraday price
    log("Attaching underlying_close to intraday options...")
    panel = attach_underlying_price(opt_clean, spot)
    log(f"Rows after attaching spot: {len(panel):,}")

    # 5) Basic sanity checks
    log("Summary by right (Call/Put):")
    log(str(panel["right"].value_counts()))

    log("Summary of days_to_expiry:")
    log(str(panel["days_to_expiry"].describe()))

    # 6) Deduplicate: same option contract at same timestamp should not appear twice
    before = len(panel)
    panel = panel.drop_duplicates(
        subset=["datetime", "expiry_date", "right", "strike_price"]
    ).reset_index(drop=True)
    after = len(panel)
    if before != after:
        log(f"Removed {before - after:,} duplicate rows from panel.")

    log(f"Saving unified intraday panel to:\n  {PANEL_PARQUET}\n  {PANEL_CSV}")
    panel.to_parquet(PANEL_PARQUET)
    panel.to_csv(PANEL_CSV, index=False)

    log("=== SCRIPT COMPLETE ===")


if __name__ == "__main__":
    main()