"""
SCRIPT 00: INCREMENTAL BREEZE OPTION DATA FETCHER

Purpose:
- Scans existing raw options data for a given UNDERLYING (from config.py)
- Identifies which expiry dates are missing (comparing to spot calendar)
- Identifies which strikes/rights we already have per expiry
- Fetches ONLY the missing contracts from Breeze API

Usage:
    python 00_fetch_missing_options.py

Requirements:
    pip install breeze_connect
"""

import sys
import os

# WORKAROUND: breeze_connect internally runs `import config` which collides with our local config.py.
# Remove current working directories from sys.path temporarily to force it to load its own config.
_local_paths = [os.path.dirname(os.path.abspath(__file__)), '', os.getcwd()]
_removed = []
for p in _local_paths:
    if p in set(sys.path): 
        sys.path.remove(p)
        _removed.append(p)

from breeze_connect import BreezeConnect

# Cleanup breeze's internally cached 'config' module so we can load our own
if "config" in sys.modules:
    del sys.modules["config"]

# Restore sys.path so we can load our project modules
for p in reversed(_removed):
    if p not in sys.path:
        sys.path.insert(0, p)

import pandas as pd
from datetime import datetime, timedelta
import time
import glob
import re
from pathlib import Path

from _config import BASE, UNDERLYING, raw_options_dir, raw_spot_dir

# ========================= CREDENTIALS =========================
API_KEY    = os.environ.get("BREEZE_API_KEY", "")
API_SECRET = os.environ.get("BREEZE_API_SECRET", "")

# ========================= PATHS ================================
RAW_OPTIONS = raw_options_dir()
RAW_SPOT    = raw_spot_dir()

# Stock code mapping for Breeze API
STOCK_CODE_MAP = {
    "NIFTY":     "NIFTY",
    "BANKNIFTY": "BANKNIFTY",
    "FINNIFTY":  "NIFFIN",
}

STOCK_CODE = STOCK_CODE_MAP.get(UNDERLYING, UNDERLYING)

# ========================= STRIKE GRID =========================
# FINNIFTY has 50pt strike steps, NIFTY 50pt, BANKNIFTY 100pt
STRIKE_STEP = {
    "NIFTY":     50,
    "BANKNIFTY": 100,
    "FINNIFTY":  50,
}.get(UNDERLYING, 50)

# How far from ATM to fetch (in points each side)
STRIKE_RANGE = 500
STRIKE_OFFSETS = list(range(-STRIKE_RANGE, STRIKE_RANGE + STRIKE_STEP, STRIKE_STEP))

OPTION_TYPES = ["call", "put"]

# Earliest date each underlying has option data on NSE
UNDERLYING_START = {
    "NIFTY":     datetime(2019, 1, 1),
    "BANKNIFTY": datetime(2019, 1, 1),
    "FINNIFTY":  datetime(2021, 10, 1),   # weekly options launched Oct 2021; pre-Oct was Thursday schedule
}

# ========================= HOLIDAYS ============================
# Load NSE market holidays for proper expiry-day shifting
_HOLIDAYS_CSV = Path(__file__).parent.parent / "5_docs" / "holidays.csv"

def load_holidays():
    """Return a set of holiday date strings (YYYY-MM-DD)."""
    if _HOLIDAYS_CSV.exists():
        df_h = pd.read_csv(_HOLIDAYS_CSV)
        return set(df_h["date"].astype(str).str.strip())
    return set()

HOLIDAYS: set = set()  # populated in main()


def adjust_for_holiday(dt):
    """Shift a date backwards until it's a non-holiday trading day (Mon-Fri)."""
    while dt.weekday() >= 5 or dt.strftime("%Y-%m-%d") in HOLIDAYS:
        dt -= timedelta(days=1)
    return dt


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


# ========================= SESSION ==============================
def get_session_token():
    if len(sys.argv) > 1:
        return sys.argv[1]
    print("\n" + "="*60)
    print("SESSION TOKEN REQUIRED")
    print("="*60)
    print(f"\n1. Go to: https://api.icicidirect.com/apiuser/login?api_key={API_KEY}")
    print("2. Login with ICICI credentials")
    print("3. Copy the session_token from redirect URL")
    print("="*60)
    return input("\nPaste session token: ").strip()


# ========================= SPOT / ATM ===========================
def load_spot_daily():
    """Load spot data and produce daily closing prices for ATM calculation."""
    spot_files = list(RAW_SPOT.glob("*.csv"))
    if not spot_files:
        log(f"ERROR: No spot CSV found in {RAW_SPOT}")
        raise SystemExit(1)

    spot = pd.read_csv(spot_files[0])
    spot["datetime"] = pd.to_datetime(spot["datetime"])
    daily = spot.groupby(spot["datetime"].dt.date)["close"].last().reset_index()
    daily.columns = ["date", "close"]
    daily["date"] = pd.to_datetime(daily["date"])
    log(f"Loaded spot daily closes: {len(daily)} days")
    return daily


def get_atm_strike(spot_daily, target_date):
    """Round the nearest closing price to the strike grid."""
    target_dt = pd.to_datetime(target_date)
    spot_daily = spot_daily.copy()
    spot_daily["diff"] = abs((spot_daily["date"] - target_dt).dt.days)
    closest = spot_daily.loc[spot_daily["diff"].idxmin(), "close"]
    return int(round(closest / STRIKE_STEP) * STRIKE_STEP)


# ========================= INVENTORY ============================
def build_existing_inventory():
    """
    Scan existing raw files and build a set of (expiry, right, strike) tuples.
    File format: BREEZE_{UNDERLYING}_{expiry}_{RIGHT}_{strike}.csv
    """
    pattern = f"BREEZE_{UNDERLYING}_*.csv"
    files = glob.glob(str(RAW_OPTIONS / pattern))

    inventory = set()               # (expiry_str, RIGHT, strike_int)
    expiry_dates = set()            # unique expiry strings we already have

    date_re = re.compile(r"\d{4}-\d{2}-\d{2}")

    for fpath in files:
        fname = os.path.basename(fpath).replace(".csv", "")
        parts = fname.split("_")
        # BREEZE_FINNIFTY_2021-10-19_CALL_18600
        if len(parts) >= 5:
            expiry = parts[2]
            right  = parts[3]
            strike = parts[4]
            try:
                inventory.add((expiry, right, int(strike)))
                expiry_dates.add(expiry)
            except ValueError:
                continue

    log(f"Existing inventory: {len(inventory)} contracts across {len(expiry_dates)} expiry dates")
    return inventory, expiry_dates


# ========================= EXPIRY CALENDAR =====================
# Key NSE policy dates
_FINNIFTY_TUE_START   = datetime(2021, 10, 15)   # FINNIFTY moved Thu→Tue
_FINNIFTY_WEEKLY_END  = datetime(2024, 11, 20)   # SEBI discontinued FINNIFTY weekly
_BANKNIFTY_WED_START  = datetime(2023, 9,  1)    # BANKNIFTY moved Thu→Wed
_BANKNIFTY_THU2_START = datetime(2025, 1,  1)    # BANKNIFTY moved back Wed→Thu
_BANKNIFTY_TUE_START  = datetime(2025, 9,  1)    # BANKNIFTY moved Thu→Tue
_NIFTY_TUE_START      = datetime(2025, 9,  1)    # NIFTY moved Thu→Tue


def get_expected_expiry_weekday(dt):
    """
    Return the NSE weekly expiry weekday integer (Mon=0 … Sun=6) for a given date,
    per each index's historical schedule.
    Returns None if weekly contracts were discontinued for that index at that date.
    """
    if UNDERLYING == "NIFTY":
        return 1 if dt >= _NIFTY_TUE_START else 3      # Thu → Tue (Sep 2025)

    elif UNDERLYING == "FINNIFTY":
        if dt >= _FINNIFTY_WEEKLY_END:
            return None   # SEBI discontinued FINNIFTY weekly contracts
        return 1 if dt >= _FINNIFTY_TUE_START else 3   # pre-Oct 2021 = Thu, after = Tue

    elif UNDERLYING == "BANKNIFTY":
        if dt >= _BANKNIFTY_TUE_START:
            return 1      # Tue (Sep 2025+)
        if dt >= _BANKNIFTY_THU2_START:
            return 3      # Thu again (Jan 2025 – Aug 2025)
        if dt >= _BANKNIFTY_WED_START:
            return 2      # Wed (Sep 2023 – Dec 2024)
        return 3          # Thu (pre Sep 2023)

    # Fallback for any other underlying
    return 3


def generate_expected_expiries(year):
    """Generate all expected weekly expiry dates for a year with holiday adjustment."""
    expiries = []
    launch = UNDERLYING_START.get(UNDERLYING, datetime(2019, 1, 1))
    start  = max(datetime(year, 1, 1), launch)
    end    = min(datetime(year, 12, 31), datetime.now())

    if start > end:
        return expiries

    current = start
    while current <= end:
        expected_wd = get_expected_expiry_weekday(current)
        if expected_wd is None:
            current += timedelta(days=1)
            continue
        if current.weekday() == expected_wd:
            # Shift backwards past holidays/weekends
            actual = adjust_for_holiday(current)
            if actual not in expiries:
                expiries.append(actual)
        current += timedelta(days=1)

    return expiries


def find_missing_expiries(existing_expiry_dates, year):
    """
    Compare holiday-adjusted expected expiries against what we already have.
    Returns list of (expiry_dt, expiry_str) tuples that are missing.
    """
    expected = generate_expected_expiries(year)
    missing  = []

    for exp_dt in expected:
        exp_str = exp_dt.strftime("%Y-%m-%d")
        if exp_str not in existing_expiry_dates:
            missing.append((exp_dt, exp_str))

    return missing


# ========================= DOWNLOAD =============================
def download_contract(breeze, expiry_str, strike, option_type):
    """Download a single option contract from Breeze. Returns (success, row_count)."""
    for attempt in range(2):
        try:
            expiry_dt = datetime.strptime(expiry_str, "%Y-%m-%d")
            from_dt   = expiry_dt - timedelta(days=7)

            response = breeze.get_historical_data_v2(
                interval="1minute",
                from_date=from_dt.strftime("%Y-%m-%dT09:15:00.000Z"),
                to_date=expiry_dt.strftime("%Y-%m-%dT15:30:00.000Z"),
                stock_code=STOCK_CODE,
                exchange_code="NFO",
                product_type="options",
                right=option_type,
                strike_price=str(strike),
                expiry_date=expiry_dt.strftime("%Y-%m-%dT06:00:00.000Z"),
            )

            if response and "Success" in response and response["Success"]:
                data = response["Success"]
                if len(data) == 0:
                    return False, 0

                df = pd.DataFrame(data)
                fname = f"BREEZE_{UNDERLYING}_{expiry_str}_{option_type.upper()}_{strike}.csv"
                df.to_csv(RAW_OPTIONS / fname, index=False)
                return True, len(df)
            return False, 0

        except Exception as e:
            if attempt == 0:
                time.sleep(2)  # back-off on error, retry once
            else:
                return False, str(e)
    return False, 0


# ========================= MAIN =================================
def main():
    RAW_OPTIONS.mkdir(parents=True, exist_ok=True)

    log(f"Underlying: {UNDERLYING}  |  Breeze stock_code: {STOCK_CODE}")
    log(f"Raw options dir: {RAW_OPTIONS}")

    # Step 1: Load spot data and holidays
    spot_daily = load_spot_daily()
    global HOLIDAYS
    HOLIDAYS = load_holidays()
    log(f"Loaded {len(HOLIDAYS)} market holidays")

    # Step 2: Build inventory of already-downloaded contracts
    inventory, existing_expiry_dates = build_existing_inventory()

    # Step 3: Find all missing expiries across all years
    launch = UNDERLYING_START.get(UNDERLYING, datetime(2019, 1, 1))
    all_years = sorted(y for y in spot_daily["date"].dt.year.unique() if y >= launch.year)
    log(f"Years to check (from {launch.date()}): {all_years}")

    all_missing = []
    for year in all_years:
        missing = find_missing_expiries(existing_expiry_dates, year)
        if missing:
            log(f"  {year}: {len(missing)} missing expiries")
            all_missing.extend(missing)
        else:
            log(f"  {year}: ✓ complete")

    if not all_missing:
        log("✓ No missing expiries found! All data is present.")
        return

    log(f"\nTotal missing expiry dates to fetch: {len(all_missing)}")

    # Step 4: Authenticate
    session_token = get_session_token()

    log("Connecting to Breeze API...")
    breeze = BreezeConnect(api_key=API_KEY)
    try:
        breeze.generate_session(api_secret=API_SECRET, session_token=session_token)
        log("✓ Connected!\n")
    except Exception as e:
        log(f"✗ Connection failed: {e}")
        return

    # Step 5: Fetch missing data
    total_new    = 0
    total_empty  = 0
    total_errors = 0

    for idx, (exp_dt, exp_str) in enumerate(all_missing, 1):
        atm = get_atm_strike(spot_daily, exp_dt)
        strikes = [atm + offset for offset in STRIKE_OFFSETS if atm + offset > 0]

        log(f"[{idx}/{len(all_missing)}] {exp_str}  ATM={atm}  ({len(strikes)*2} contracts)")

        # Try the expected date first
        found_any = False
        for strike in strikes:
            for opt_type in OPTION_TYPES:
                key = (exp_str, opt_type.upper(), strike)
                if key in inventory:
                    continue  # already have it

                success, result = download_contract(breeze, exp_str, strike, opt_type)
                if success:
                    int_new = int(total_new) + 1
                    total_new = int_new
                    inventory.add(key)
                    found_any = True
                else:
                    int_empty = int(total_empty) + 1
                    total_empty = int_empty
                # No sleep — fire requests as fast as the API allows;
                # back-off only on error (handled inside download_contract)

        if found_any:
            log(f"  ✓ Downloaded (new files so far: {total_new})")
            continue

        log(f"  ✗ No data on {exp_str} (market closed or invalid)")

    # Summary
    final_count = len(glob.glob(str(RAW_OPTIONS / "*.csv")))
    print("\n" + "="*60)
    print(f"SUMMARY — {UNDERLYING}")
    print("="*60)
    print(f"  New files downloaded : {total_new}")
    print(f"  Empty responses      : {total_empty}")
    print(f"  Total raw files now  : {final_count}")
    print("="*60)


if __name__ == "__main__":
    print("="*60)
    print(f"INCREMENTAL OPTIONS FETCHER — {UNDERLYING}")
    print("Scans existing data. Downloads ONLY what's missing.")
    print("="*60)
    main()
