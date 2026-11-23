"""Simulator-agnostic skip-logic KL routing and cross-fitted PPI++ fieldwork planning.

Drop-in NumPy utilities for multi-module household and longitudinal surveys
(XLSForm / KoBoToolbox `relevant` filters, MICS modules, and panel follow-ups).
Works with probability tables from any LLM persona simulator, tabular foundation
model, or empirical-Bayes / gradient-boosted survey predictor.
"""
from __future__ import annotations

import numpy as np


def project_skip_probability(
    probs: np.ndarray,
    rho: np.ndarray | float,
    skip_idx: int = -1,
    floor: float = 0.0,
) -> np.ndarray:
    """Simultaneous forward/reverse KL projection onto {q in Delta^{K-1} : q[skip_idx] = rho}.

    With ``floor=0.0`` (default), adjusts non-ask or wave-attrition mass to ``rho`` while
    leaving asked-conditional substantive answer odds strictly invariant for every row with
    positive asked mass. When ``floor > 0.0`` (with ``floor < 1 / K``), applies convex
    epsilon-smoothing ``floor + (1 - K * floor) * out`` after projection for log-loss
    scoring, which shifts ``out[:, skip_idx]`` and odds proportionally to ``floor``.
    """
    q = np.asarray(probs, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] < 2:
        raise ValueError("probs must be a 2D array of shape (n_respondents, n_categories >= 2).")
    if not np.all(np.isfinite(q)) or np.any(q < 0.0):
        raise ValueError("probs must contain finite nonnegative entries.")
    k = q.shape[1]
    if isinstance(skip_idx, bool) or not isinstance(skip_idx, (int, np.integer)):
        raise ValueError("skip_idx must be an integer.")
    if skip_idx < -k or skip_idx >= k:
        raise ValueError(f"skip_idx={skip_idx} is out of bounds for K={k}.")
    floor_f = float(floor)
    if not np.isfinite(floor_f) or floor_f < 0.0 or floor_f >= 1.0 / k:
        raise ValueError(f"floor must be finite and satisfy 0 <= floor < 1/K ({1.0 / k:.6g}).")
    r_arr = np.asarray(rho, dtype=np.float64)
    if not np.all(np.isfinite(r_arr)) or np.any((r_arr < 0.0) | (r_arr > 1.0)):
        raise ValueError("rho must contain finite probabilities in [0, 1].")
    if r_arr.ndim == 0:
        r = np.full(q.shape[0], float(r_arr), dtype=np.float64)
    elif r_arr.ndim == 1 and r_arr.shape[0] == q.shape[0]:
        r = r_arr
    else:
        raise ValueError("rho must be a scalar or 1D array matching probs.shape[0].")
    s = int(skip_idx) % k
    asked = [j for j in range(k) if j != s]
    asked_mass = q[:, asked]
    denom = asked_mass.sum(axis=1, keepdims=True)
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    cond = np.where(denom > 0.0, asked_mass / safe_denom, 1.0 / (k - 1))
    out = np.empty_like(q)
    out[:, asked] = (1.0 - r[:, None]) * cond
    out[:, s] = r
    return floor_f + (1.0 - k * floor_f) * out if floor_f > 0.0 else out


def ppi_categorical_ci(
    y_labeled: np.ndarray,
    probs_labeled_oof: np.ndarray,
    probs_unlabeled: np.ndarray,
    z: float = 1.96,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cross-fitted clipped PPI++ category shares, confidence intervals, and sample multipliers.

    Parameters
    ----------
    y_labeled : integer array of shape (n,) with primary interview category codes in 0..K-1.
    probs_labeled_oof : cross-fitted (out-of-fold) simulator probabilities of shape (n, K).
    probs_unlabeled : simulator probabilities on augmented / unlabeled respondents of shape (N, K).
    z : positive normal critical value (default 1.96 for 95% confidence intervals).

    Returns
    -------
    est, ci_low, ci_high, n_eff_mult : each of shape (K,), where
        `n_eff_mult = max((SE_human / SE_PPI)^2, 1.0)` is the displayed effective
        primary-interview sample-size multiplier clipped at 1.0.
    """
    p_lab = np.asarray(probs_labeled_oof, dtype=np.float64)
    p_unl = np.asarray(probs_unlabeled, dtype=np.float64)
    if p_lab.ndim != 2 or p_unl.ndim != 2 or p_lab.shape[1] < 2 or p_lab.shape[1] != p_unl.shape[1]:
        raise ValueError("probs_labeled_oof and probs_unlabeled must be 2D arrays with matching K >= 2.")
    if not (np.all(np.isfinite(p_lab)) and np.all(np.isfinite(p_unl))):
        raise ValueError("probability arrays must contain finite values.")
    if np.any((p_lab < 0.0) | (p_lab > 1.0)) or np.any((p_unl < 0.0) | (p_unl > 1.0)):
        raise ValueError("probability arrays must lie in [0, 1].")
    n, k = p_lab.shape
    n_unl = p_unl.shape[0]
    if n < 2 or n_unl < 2:
        raise ValueError("ppi_categorical_ci requires at least 2 labeled and 2 unlabeled observations.")
    z_f = float(z)
    if not np.isfinite(z_f) or z_f <= 0.0:
        raise ValueError("z must be a finite positive scalar.")
    y_arr = np.asarray(y_labeled)
    if y_arr.ndim != 1 or y_arr.shape[0] != n:
        raise ValueError("y_labeled must be a 1D array matching probs_labeled_oof.shape[0].")
    if y_arr.dtype == np.bool_ or not np.issubdtype(y_arr.dtype, np.integer):
        raise ValueError("y_labeled must contain integer category indices (non-boolean, non-float).")
    y_int = y_arr.astype(np.int64, copy=False)
    if np.any((y_int < 0) | (y_int >= k)):
        raise ValueError(f"y_labeled entries must satisfy 0 <= y < {k}.")
    y_oh = np.eye(k, dtype=np.float64)[y_int]
    cov_yp = ((y_oh - y_oh.mean(axis=0)) * (p_lab - p_lab.mean(axis=0))).sum(axis=0) / (n - 1)
    denom = p_lab.var(axis=0, ddof=1) + (n / n_unl) * p_unl.var(axis=0, ddof=1)
    lam = np.where(denom > 1e-15, np.clip(cov_yp / np.maximum(denom, 1e-15), 0.0, 1.0), 0.0)
    est = y_oh.mean(axis=0) + lam * (p_unl.mean(axis=0) - p_lab.mean(axis=0))
    se = np.sqrt((y_oh - lam * p_lab).var(axis=0, ddof=1) / n + (lam ** 2) * p_unl.var(axis=0, ddof=1) / n_unl)
    se_human = np.sqrt(y_oh.var(axis=0, ddof=1) / n)
    n_eff_mult = np.where(se > 1e-15, np.maximum((se_human / np.maximum(se, 1e-15)) ** 2, 1.0), 1.0)
    return est, est - z_f * se, est + z_f * se, n_eff_mult


def interview_budget_plan(
    target_effective_n: int,
    n_eff_multiplier: float,
    cost_per_interview: float = 1.0,
) -> dict[str, float]:
    """Translate an empirical PPI++ sample multiplier into primary interview budget savings."""
    if isinstance(target_effective_n, bool) or not isinstance(target_effective_n, (int, np.integer)) or target_effective_n < 1:
        raise ValueError("target_effective_n must be a positive integer.")
    mult_f = float(n_eff_multiplier)
    cost_f = float(cost_per_interview)
    if not np.isfinite(mult_f) or mult_f <= 0.0:
        raise ValueError("n_eff_multiplier must be a finite positive number.")
    if not np.isfinite(cost_f) or cost_f < 0.0:
        raise ValueError("cost_per_interview must be a finite nonnegative number.")
    mult = max(mult_f, 1.0)
    required_n = int(np.ceil(target_effective_n / mult))
    saved_n = max(target_effective_n - required_n, 0)
    return {
        "target_effective_interviews": float(target_effective_n),
        "required_primary_interviews": float(required_n),
        "interviews_saved": float(saved_n),
        "budget_reduction_pct": 100.0 * saved_n / target_effective_n,
        "estimated_cost_saved": saved_n * cost_f,
    }


if __name__ == "__main__":
    base = np.array([[0.36, 0.24, 0.20, 0.20], [0.10, 0.15, 0.25, 0.50], [0.05, 0.05, 0.10, 0.80]])
    routed = project_skip_probability(base, rho=np.array([0.04, 0.62, 0.96]), skip_idx=-1)
    assert np.allclose(routed[0], [0.432, 0.288, 0.240, 0.040])
    assert np.allclose(routed[:, :-1] / routed[:, :-1].sum(axis=1, keepdims=True), base[:, :-1] / base[:, :-1].sum(axis=1, keepdims=True))
    plan = interview_budget_plan(target_effective_n=1000, n_eff_multiplier=1.36, cost_per_interview=45.0)
    print("Routed row 0:", np.round(routed[0], 4).tolist(), "| RECS peak budget plan:", plan)
