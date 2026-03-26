import os
import sys
from pathlib import Path

# ENVIRONMENT VARIABLE PATCHES
env_out = os.environ.get("SWEEP_OUT_DIR")
if env_out:
    SWEEP_DIR = Path(env_out)
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
else:
    SWEEP_DIR = None

import pandas as pd
import numpy as np

import _config
if SWEEP_DIR:
    def patched_backtest_dir(underlying=None): return SWEEP_DIR
    def patched_trades_short(underlying=None):
        u = underlying or os.environ.get("UNDERLYING", "NIFTY")
        return SWEEP_DIR / f"{u}_trades_short.parquet"
    def patched_daily_returns(underlying=None):
        u = underlying or os.environ.get("UNDERLYING", "NIFTY")
        return SWEEP_DIR / f"{u}_daily_returns_short.parquet"
    def patched_manual_dir(): return SWEEP_DIR / "manual"

    _config.backtest_dir = patched_backtest_dir
    _config.trades_short_parquet = patched_trades_short
    _config.daily_returns_short_parquet = patched_daily_returns
    _config.manual_dir = patched_manual_dir

for k in _config.PARAMS.keys():
    env_v = os.environ.get(f"PARAM_{k}")
    if env_v is not None:
        if env_v == "None": _config.PARAMS[k] = None
        elif env_v == "True": _config.PARAMS[k] = True
        elif env_v == "False": _config.PARAMS[k] = False
        else:
            try: _config.PARAMS[k] = float(env_v)
            except: _config.PARAMS[k] = env_v

import D_backtest_engine
if SWEEP_DIR:
    D_backtest_engine.OUTPUT_DIR = SWEEP_DIR

if __name__ == "__main__":
    D_backtest_engine.main()
