"""
Split Conformal Prediction safety filter & coverage calibration for defensive line switching.

Implements:
  1. Selective-Classification Safety Gate (False-Safe Risk Control):
     Calibrates threshold `q_hat` on unsafe/collapsing switches in D_cal so that
     admitting switches with `p_hat(safe | x) > q_hat` bounds False-Safe Rate <= alpha.
  2. Conformal Shortlist Coverage:
     Calibrates threshold on mitigating switches so the shortlist captures a true
     mitigating switch with probability >= 1 - alpha.
"""

from __future__ import annotations

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample (n + 1) upper conformal quantile at level (1 - alpha)."""
    n = len(scores)
    if n == 0:
        return 1.0
    q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, q_level, method="higher"))


def calibrate_safety_threshold(
    p_safe_cal: np.ndarray,
    y_safe_cal: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """
    Compute `q_hat` such that admitting switches with `p_safe > q_hat`
    controls the False-Safe Rate on unsafe switches at target risk `alpha`.
    """
    unsafe_scores = p_safe_cal[y_safe_cal < 0.5]
    return conformal_quantile(unsafe_scores, alpha=alpha)


def calibrate_coverage_threshold(
    p_mitig_cal: np.ndarray,
    y_mitig_cal: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """
    Compute `q_cov` such that admitting switches with `p_mitig >= q_cov`
    retains truly mitigating switches with probability >= 1 - alpha.
    """
    pos_scores = p_mitig_cal[y_mitig_cal >= 0.5]
    if len(pos_scores) == 0:
        return 0.0
    # Nonconformity score s_i = 1 - p_mitig; p >= 1 - q(1 - p)
    nonconf = 1.0 - pos_scores
    q_nonconf = conformal_quantile(nonconf, alpha=alpha)
    return max(0.0, 1.0 - q_nonconf)


def evaluate_conformal_filter(
    graphs: list[dict],
    probs_no_collapse: list[np.ndarray],
    probs_mitig: list[np.ndarray],
    q_safe: float,
    top_k: int = 3,
) -> dict:
    """
    Evaluate Top-K shortlist with vs. without Split Conformal Safety Filter.
    """
    raw_coll, raw_mitig, raw_safe = 0, 0, 0
    conf_coll, conf_mitig, conf_safe = 0, 0, 0
    conf_admitted_total = 0
    conf_abstain = 0
    n_graphs = len(graphs)

    for g, p_nc, p_m in zip(graphs, probs_no_collapse, probs_mitig):
        mask = g["eval_mask"].numpy()
        y_nc = g["y_no_collapse"].numpy()[mask]
        y_m = g["y_mitigated"].numpy()[mask]
        y_s = g["y_ac_safe"].numpy()[mask]
        p_nc_v = p_nc[mask]
        p_m_v = p_m[mask]

        if len(p_m_v) == 0:
            continue

        # Combined ranking score: P(mitigated) * P(no_collapse)
        rank_score = p_m_v * p_nc_v
        order = np.argsort(-rank_score)

        # 1. Raw Top-1 / Top-K
        top1 = order[0]
        if y_nc[top1] < 0.5:
            raw_coll += 1
        topk = order[:top_k]
        if (y_m[topk] >= 0.5).any():
            raw_mitig += 1
        if (y_s[topk] >= 0.5).any():
            raw_safe += 1

        # 2. Split Conformal Filtered Top-K (only admit if p_no_collapse > q_safe)
        admitted = [idx for idx in order if p_nc_v[idx] > q_safe]
        conf_admitted_total += len(admitted)
        if not admitted:
            conf_abstain += 1
            # Abstain -> fall back to No-Action (collapsed iff base_collapsed)
            if g["base_collapsed"]:
                conf_coll += 1
        else:
            sel = admitted[:top_k]
            if y_nc[sel[0]] < 0.5:
                conf_coll += 1
            if (y_m[sel] >= 0.5).any():
                conf_mitig += 1
            if (y_s[sel] >= 0.5).any():
                conf_safe += 1

    n = max(n_graphs, 1)
    return {
        "n_graphs": n_graphs,
        "raw_top1_coll_pct": 100.0 * raw_coll / n,
        "raw_topk_mitig_pct": 100.0 * raw_mitig / n,
        "raw_topk_safe_pct": 100.0 * raw_safe / n,
        "conf_top1_coll_pct": 100.0 * conf_coll / n,
        "conf_topk_mitig_pct": 100.0 * conf_mitig / n,
        "conf_topk_safe_pct": 100.0 * conf_safe / n,
        "conf_abstain_pct": 100.0 * conf_abstain / n,
        "avg_shortlist_size": conf_admitted_total / n,
    }
