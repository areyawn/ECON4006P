"""
SCRIPT 2: ADD STRUCTURAL FIELDS, IV AND GREEKS FOR NIFTY OPTIONS

- Reads NIFTY_intraday_panel.parquet (built by A2_import_intraday.py)
- Adds ATM strike & moneyness
- Computes time-to-maturity in years
- Computes Black–Scholes IV and Greeks per option
- Saves NIFTY_intraday_research.parquet + CSV
"""

from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime

# ====================== CONFIG ======================

from _config import (
    BASE,
    UNDERLYING,
    research_dir,
    manual_dir,
    panel_parquet,
    research_parquet,
    research_csv,
)

BASE_DIR = BASE
INTERMEDIATE_DIR = research_dir()
MANUAL_DIR = manual_dir()
PANEL_PARQUET = panel_parquet()
RESEARCH_PARQUET = research_parquet()
RESEARCH_CSV = research_csv()

INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
MANUAL_DIR.mkdir(parents=True, exist_ok=True)

# risk-free and other BS params (you can refine later)
from _config import RISK_FREE_RATE as RISK_FREE_ANNUAL, DIVIDEND_YIELD
MIN_TTM_DAYS     = 0.5     # floor to avoid zero TTM


def log(msg: str) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {msg}")


# ====================== BLACK–SCHOLES HELPERS ======================

from math import log as ln, sqrt, exp
from math import erf

def norm_cdf(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + erf(x / np.sqrt(2.0)))

def norm_pdf(x: float) -> float:
    """Standard normal PDF."""
    return (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * x * x)

def bs_option_price_greeks(S, K, T, r, q, sigma, right):
    """
    Black–Scholes price + Greeks (per option).
    right: 'Call' or 'Put'
    Returns dict with price, delta, gamma, vega, theta.
    """
    # Protect against invalid inputs
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return {"price": np.nan, "delta": np.nan,
                "gamma": np.nan, "vega": np.nan, "theta": np.nan}

    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT

    nd1 = norm_cdf(d1)
    nd2 = norm_cdf(d2)
    pdf_d1 = norm_pdf(d1)

    disc_r = np.exp(-r * T)
    disc_q = np.exp(-q * T)

    if str(right).upper() == "CALL":
        price = disc_q * S * nd1 - disc_r * K * nd2
        delta = disc_q * nd1
        theta = (
            - (S * disc_q * pdf_d1 * sigma) / (2 * sqrtT)
            - r * K * disc_r * nd2
            + q * S * disc_q * nd1
        )
    else:  # Put
        nmd1 = norm_cdf(-d1)
        nmd2 = norm_cdf(-d2)
        price = disc_r * K * nmd2 - disc_q * S * nmd1
        delta = disc_q * (nd1 - 1.0)
        theta = (
            - (S * disc_q * pdf_d1 * sigma) / (2 * sqrtT)
            + r * K * disc_r * nmd2
            - q * S * disc_q * nmd1
        )

    gamma = (disc_q * pdf_d1) / (S * sigma * sqrtT)
    vega = S * disc_q * pdf_d1 * sqrtT  # per 1.0 change in sigma

    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
    }


def implied_vol_newton(S, K, T, r, q, market_price, right,
                       initial_sigma=0.2, max_iter=50, tol=1e-6):
    """
    Simple Newton–Raphson IV solver. Returns np.nan if it fails.
    """
    if market_price <= 0 or S <= 0 or K <= 0 or T <= 0:
        return np.nan

    sigma = initial_sigma
    for _ in range(max_iter):
        greeks = bs_option_price_greeks(S, K, T, r, q, sigma, right)
        model_price = greeks["price"]
        if not np.isfinite(model_price):
            return np.nan

        diff = model_price - market_price
        if abs(diff) < tol:
            return sigma

        # approximate vega (derivative wrt sigma)
        vega = greeks["vega"]
        if vega <= 1e-8 or not np.isfinite(vega):
            return np.nan

        sigma -= diff / vega
        if sigma <= 0:
            return np.nan

    return np.nan


# ====================== MAIN PROCESS ======================

def add_atm_and_moneyness(df: pd.DataFrame) -> pd.DataFrame:
    """Add atm_strike and moneyness_abs / moneyness_abs_pts."""
    strike_step = {"NIFTY": 50, "BANKNIFTY": 100, "FINNIFTY": 50}.get(UNDERLYING, 50)
    atm = (df["underlying_close"] / strike_step).round() * strike_step
    df["atm_strike"] = atm
    df["moneyness_abs_pts"] = df["strike_price"] - df["atm_strike"]
    df["moneyness_abs"] = df["moneyness_abs_pts"].abs()
    return df


def add_ttm_years(df: pd.DataFrame) -> pd.DataFrame:
    """Compute time-to-maturity in years, with a small floor."""
    # If days_to_expiry already exists, use it; else compute from dates
    if "days_to_expiry" not in df.columns:
        df["days_to_expiry"] = (
            pd.to_datetime(df["expiry_date"]).dt.normalize()
            - pd.to_datetime(df["date"]).astype("datetime64[ns]")
        ).dt.days

    # Apply a minimum (e.g. 0.5 days) to avoid zero
    dte_days = df["days_to_expiry"].clip(lower=MIN_TTM_DAYS)
    df["ttm_years"] = dte_days / 365.0
    return df


def compute_iv_and_greeks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute IV and Greeks row-wise.
    """
    log("Computing IV and Greeks (this may take some time)...")

    S = df["underlying_close"].values
    K = df["strike_price"].values
    T = df["ttm_years"].values
    r = RISK_FREE_ANNUAL
    q = DIVIDEND_YIELD
    market_price = df["close"].values
    rights = df["right"].values

    iv_list = []
    delta_list = []
    gamma_list = []
    vega_list = []
    theta_list = []

    for i in range(len(df)):
        iv = implied_vol_newton(S[i], K[i], T[i], r, q, market_price[i], rights[i])
        iv_list.append(iv)

        if np.isnan(iv):
            delta_list.append(np.nan)
            gamma_list.append(np.nan)
            vega_list.append(np.nan)
            theta_list.append(np.nan)
        else:
            g = bs_option_price_greeks(S[i], K[i], T[i], r, q, iv, rights[i])
            delta_list.append(g["delta"])
            gamma_list.append(g["gamma"])
            vega_list.append(g["vega"])
            theta_list.append(g["theta"])

    df["iv"] = iv_list
    df["delta"] = delta_list
    df["gamma"] = gamma_list
    df["vega"] = vega_list
    df["theta"] = theta_list

    return df


def main():
    log(f"=== {UNDERLYING}: ADD STRUCTURAL FIELDS, IV & GREEKS ===")

    # 1) Load panel
    log(f"Loading panel from {PANEL_PARQUET}")
    df = pd.read_parquet(PANEL_PARQUET)

    # 2) Structural enrichments
    df = add_atm_and_moneyness(df)
    df = add_ttm_years(df)

    # 3) Compute IV and Greeks
    df = compute_iv_and_greeks(df)

    # 4) Save research table (Parquet + CSV)
    log(f"Saving research table to:\n  {RESEARCH_PARQUET}\n  {RESEARCH_CSV}")
    df.to_parquet(RESEARCH_PARQUET)
    df.to_csv(RESEARCH_CSV, index=False)

    log("=== SCRIPT COMPLETE ===")


if __name__ == "__main__":
    main()