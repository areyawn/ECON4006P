"""
Hidden Markov Model Regime Detection — Phase 7 Upgrade.

Fits an N-state Gaussian HMM on daily realised variance (from vol table).
N_HMM_STATES is configured in _config.py (default: 3 for Low / Mid / High regimes).
States are labelled by sorted mean RV (0 = lowest volatility regime).

Used as:
  - Backtest filter (skip High-regime entries via hmm_max_regime param)
  - Stratification in exploratory analysis
  - Interaction term in VRP decomposition

Requires: hmmlearn (pip install hmmlearn)
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import yeojohnson


def _apply_yeojohnson(x, lam):
    """Apply Yeo-Johnson transform with a fixed lambda.
    
    This is used in the quick-decode path to apply the SAME transformation
    learned during model fitting, avoiding re-estimation of lambda.
    """
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x, dtype=float)
    pos = x >= 0
    neg = ~pos
    if lam != 0:
        out[pos] = ((x[pos] + 1) ** lam - 1) / lam
    else:
        out[pos] = np.log(x[pos] + 1)
    if lam != 2:
        out[neg] = -((-x[neg] + 1) ** (2 - lam) - 1) / (2 - lam)
    else:
        out[neg] = -np.log(-x[neg] + 1)
    return out


def _sort_states_by_mean(means: np.ndarray, covars: np.ndarray, transmat: np.ndarray,
                         startprob: np.ndarray):
    """
    Return a mapping from current state index → sorted state index (0=lowest RV mean).
    Also returns reordered means, covars, transmat, startprob.
    """
    order = np.argsort(means.ravel())
    inv_order = np.empty_like(order)
    for new_idx, old_idx in enumerate(order):
        inv_order[old_idx] = new_idx
    return inv_order, means[order], covars[order], transmat[np.ix_(order, order)], startprob[order]


def fit_hmm(
    daily_rv: np.ndarray,
    n_states: int = 3,
    n_iter: int = 200,
    random_state: int = 42,
) -> tuple:
    """
    Fit a Gaussian HMM on daily RV.
    
    Uses log(RV) + Yeo-Johnson transformation to Gaussianise the marginal
    distribution before fitting, addressing the well-documented leptokurtosis
    of volatility time series.

    Returns (model, state_sequence, state_probabilities, state_mapping, lam)
    where state_mapping[i] = sorted state for original state i,
    and lam is the Yeo-Johnson lambda for reuse in quick-decode.
    """
    try:
        from hmmlearn import hmm as _hmm
    except ImportError:
        raise ImportError("hmmlearn not installed. Run: pip install hmmlearn")

    # Log transform first, then Yeo-Johnson to Gaussianise
    log_rv = np.log(daily_rv.clip(min=1e-6, max=2.0))
    X_transformed, lam = yeojohnson(log_rv)
    X = X_transformed.reshape(-1, 1)

    model = _hmm.GaussianHMM(
        n_components=n_states,
        covariance_type="full",
        n_iter=n_iter,
        random_state=random_state,
    )
    model.fit(X)

    # Viterbi decode
    state_seq = model.predict(X)
    state_probs = model.predict_proba(X)   # (n_obs, n_states)

    # Re-order states so 0 = lowest variance, 2 = highest
    state_mapping, new_means, new_covars, new_transmat, new_startprob = _sort_states_by_mean(
        model.means_, model.covars_, model.transmat_, model.startprob_
    )
    sorted_seq   = np.array([state_mapping[s] for s in state_seq])
    # Re-order probability columns to match sorted states
    sorted_probs = state_probs[:, np.argsort(state_mapping)]

    return model, sorted_seq, sorted_probs, state_mapping, lam


def _validate_regime_ordering(daily_rv: np.ndarray, seq: np.ndarray, n_states: int) -> bool:
    """
    Check that the assigned regimes are monotonically ordered by actual mean RV.
    Returns True if valid (mean_rv[0] < mean_rv[1] < mean_rv[2]).
    Returns False if any regime is inverted — triggers a retry.
    """
    means = []
    for s in range(n_states):
        mask = seq == s
        if mask.sum() == 0:
            return False  # degenerate: empty state
        means.append(float(np.mean(daily_rv[mask])))
    
    # Check monotone increase
    for i in range(len(means) - 1):
        if means[i] >= means[i + 1]:
            print(f"  [HMM WARNING] State ordering inverted: "
                  f"mean_rv = {[f'{m:.6f}' for m in means]}. Retrying...")
            return False
    return True


def build_hmm_regime_table(
    volatility_parquet_path: Path,
    output_parquet_path: Path,
    n_states: int = 3,
    n_iter: int = 200,
    min_fit_obs: int = 252,
) -> pd.DataFrame:
    """
    Load vol table, fit HMM on RV using an expanding window, save regime labels.
    To avoid look-ahead bias, regime for day T+1 relies ONLY on data up to day T.
    Model is refit every 21 days to save compute.

    Returns DataFrame with: date, rv, regime, regime_prob_low, regime_prob_mid, regime_prob_high
    """
    vt = pd.read_parquet(volatility_parquet_path)
    vt["date"] = pd.to_datetime(vt["date"]).dt.normalize()
    # Use rv_hmm if available — this is the cap-only series that retains
    # gap days so the HMM sees the full volatility distribution including
    # extreme regimes. Falls back to rv if rv_hmm not present.
    rv_col = "rv_hmm" if "rv_hmm" in vt.columns else "rv"
    vt = vt.sort_values("date").dropna(subset=[rv_col]).reset_index(drop=True)
    rv = vt[rv_col].values
    n_obs = len(rv)

    regimes = np.full(n_obs, np.nan)
    probs_low = np.full(n_obs, np.nan)
    probs_mid = np.full(n_obs, np.nan)
    probs_high = np.full(n_obs, np.nan)

    last_model = None
    state_mapping = None
    last_lambda = None   # Yeo-Johnson lambda from most recent refit

    print(f"  Running expanding window HMM on {n_obs} days (refit every 21 days)...")
    for t in range(min_fit_obs, n_obs):
        train_rv = rv[:t+1]
        
        # Refit every 21 days or if we don't have a model yet
        if t % 21 == 0 or last_model is None:
            _fitted = False
            for _seed in [42, 123, 7, 999, 2024]:
                try:
                    model, seq, probs, mapping, lam = fit_hmm(
                        train_rv, n_states=n_states, n_iter=n_iter, random_state=_seed
                    )
                    if _validate_regime_ordering(train_rv, seq, n_states):
                        last_model = model
                        state_mapping = mapping
                        last_lambda = lam
                        _fitted = True
                        break
                    # else: retry with next seed
                except Exception as e:
                    print(f"Exception during fit: {e}")
                    continue
            if not _fitted and last_model is None:
                # No valid fit found — skip this window, carry forward NaN
                pass
        else:
            # Quick decode using existing model with CACHED lambda
            if last_model is not None and last_lambda is not None:
                try:
                    log_rv_decode = np.log(np.clip(train_rv, 1e-6, 2.0))
                    X = _apply_yeojohnson(log_rv_decode, last_lambda).reshape(-1, 1)
                    seq_raw = last_model.predict(X)
                    probs_raw = last_model.predict_proba(X)
                    seq = np.array([state_mapping[s] for s in seq_raw])
                    probs = probs_raw[:, np.argsort(state_mapping)]
                except Exception as e:
                    print(f"Exception during decode: {e}")
                    pass
        
        # Assign forecast to NEXT day (T+1)
        # Prediction for t+1 uses seq[-1] (viterbi state at day t using data 0:t)
        if last_model is not None and t + 1 < n_obs:
            regimes[t+1] = seq[-1]
            if n_states == 3:
                probs_low[t+1] = probs[-1, 0]
                probs_mid[t+1] = probs[-1, 1]
                probs_high[t+1] = probs[-1, 2]

    out = vt[["date", "rv"]].copy()
    out["regime"] = regimes
    if n_states == 3:
        out["regime_prob_low"]  = probs_low
        out["regime_prob_mid"]  = probs_mid
        out["regime_prob_high"] = probs_high

    # Post-hoc re-labeling to ensure 0 = lowest mean rv, regardless of per-window sort consistency.
    # Fixes inversion when expanding-window HMM convereges to a stable but inverted labelling across BANKNIFTY's bimodal RV.
    valid_mask = out['regime'].notna()
    if valid_mask.sum() > 0:
        regime_means = out[valid_mask].groupby("regime")["rv"].mean()
        sorted_labels = regime_means.sort_values().index.tolist()
        if sorted_labels != list(range(len(sorted_labels))):
            label_map = {old_label: new_label for new_label, old_label in enumerate(sorted_labels)}
            print(f"    [HMM] Post-hoc relabelling applied: {label_map}")
            out.loc[valid_mask, 'regime'] = out.loc[valid_mask, 'regime'].map(label_map)
    
    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_parquet_path, index=False)
    return out


def regime_summary(hmm_df: pd.DataFrame) -> pd.DataFrame:
    """Print a summary of regime distribution and mean RV per regime."""
    n_unique = int(hmm_df["regime"].dropna().nunique())
    labels = {0: "Low", 1: "Elevated"} if n_unique <= 2 else {0: "Low", 1: "Mid", 2: "High"}
    rows = []
    for regime, grp in hmm_df.groupby("regime"):
        rows.append({
            "Regime": f"{regime} ({labels.get(regime, '?')})",
            "Days": len(grp),
            "Pct": f"{100 * len(grp) / len(hmm_df):.1f}%",
            "Mean RV": f"{grp['rv'].mean():.6f}",
            "Std RV":  f"{grp['rv'].std():.6f}",
        })
    return pd.DataFrame(rows)


def main():
    """Fit HMM regime model for configured underlying."""
    from _config import volatility_table_parquet, hmm_regime_parquet, manual_dir, UNDERLYING

    vtp = volatility_table_parquet()
    out = hmm_regime_parquet()
    if not vtp.exists():
        print(f"Volatility table not found: {vtp}. Run volatility_metrics.py first.")
        return

    # N_HMM_STATES is set in _config.py (3-state: Low / Mid / High).
    from _config import N_HMM_STATES
    n_states = N_HMM_STATES
    print(f"Fitting {n_states}-state HMM on daily RV for {UNDERLYING}...")
    try:
        hmm_df = build_hmm_regime_table(vtp, out, n_states=n_states)
    except ImportError as e:
        print(str(e))
        return

    summary = regime_summary(hmm_df)
    print("\nHMM Regime Summary:")
    print(summary.to_string(index=False))

    csv_path = manual_dir() / f"{UNDERLYING}_hmm_regimes.csv"
    manual_dir().mkdir(parents=True, exist_ok=True)
    hmm_df.to_csv(csv_path, index=False)
    print(f"\nSaved: {out}")
    print(f"CSV:   {csv_path}")


if __name__ == "__main__":
    main()
