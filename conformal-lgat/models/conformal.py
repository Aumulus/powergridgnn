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


def calibrate_safety_threshold_scenario(
    cal_graphs: list[dict],
    cal_probs_nc: list[np.ndarray],
    alpha: float = 0.10,
) -> float:
    """
    Scenario-level Split Conformal calibration (exchangeable across independent faults):
    For each calibration fault containing >=1 unsafe switch, record the maximum
    predicted non-collapse probability among unsafe switches, then take the
    (1 - alpha) finite-sample quantile across scenarios.
    """
    scenario_max = []
    for g, p_nc in zip(cal_graphs, cal_probs_nc):
        mask = g["eval_mask"].numpy()
        y_nc = g["y_no_collapse"].numpy()[mask]
        p_v = p_nc[mask]
        unsafe = p_v[y_nc < 0.5]
        if len(unsafe) > 0:
            scenario_max.append(float(np.max(unsafe)))
    return conformal_quantile(np.asarray(scenario_max, dtype=np.float64), alpha=alpha)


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


def compute_scenario_false_safe_rate(
    graphs: list[dict],
    probs_nc: list[np.ndarray],
    q_safe: float,
) -> tuple[float, int]:
    """
    Empirical scenario-level False-Safe Rate: fraction of scenarios with >=1 unsafe switch
    where at least one unsafe switch has p_nc > q_safe.
    """
    n_unsafe_scenarios, n_viol = 0, 0
    for g, p_nc in zip(graphs, probs_nc):
        mask = g["eval_mask"].numpy()
        y_nc = g["y_no_collapse"].numpy()[mask]
        p_v = p_nc[mask]
        unsafe = p_v[y_nc < 0.5]
        if len(unsafe) > 0:
            n_unsafe_scenarios += 1
            if float(np.max(unsafe)) > q_safe:
                n_viol += 1
    return (100.0 * n_viol / max(n_unsafe_scenarios, 1)), n_unsafe_scenarios


def evaluate_conformal_filter(
    graphs: list[dict],
    probs_no_collapse: list[np.ndarray],
    probs_mitig: list[np.ndarray],
    q_safe: float,
    top_k: int = 3,
) -> dict:
    """
    Evaluate Top-1, Top-K, Raw+Verify, and Conformal Screen-Then-Verify.
    """
    raw_coll, raw_mitig1, raw_mitig, raw_safe = 0, 0, 0, 0
    raw_ver_coll, raw_ver_mitig = 0, 0
    conf_coll, conf_mitig1, conf_mitig, conf_safe = 0, 0, 0, 0
    ver_coll, ver_mitig, ver_safe = 0, 0, 0
    ver_calls_total = 0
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
        if y_m[top1] >= 0.5:
            raw_mitig1 += 1
        topk = order[:top_k]
        if (y_m[topk] >= 0.5).any():
            raw_mitig += 1
        if (y_s[topk] >= 0.5).any():
            raw_safe += 1

        # Raw Top-K + AC Verification (uncalibrated ablation)
        raw_safe_cands = [idx for idx in topk if y_nc[idx] >= 0.5]
        if not raw_safe_cands:
            if g["base_collapsed"]:
                raw_ver_coll += 1
        else:
            best_raw = max(raw_safe_cands, key=lambda idx: (y_s[idx], y_m[idx], y_nc[idx]))
            if y_nc[best_raw] < 0.5:
                raw_ver_coll += 1
            if y_m[best_raw] >= 0.5:
                raw_ver_mitig += 1

        # 2. Split Conformal Filtered Top-1 / Top-K + Screen-Then-Verify
        admitted = [idx for idx in order if p_nc_v[idx] > q_safe]
        conf_admitted_total += len(admitted)
        if not admitted:
            conf_abstain += 1
            if g["base_collapsed"]:
                conf_coll += 1
                ver_coll += 1
        else:
            sel = admitted[:top_k]
            if y_nc[sel[0]] < 0.5:
                conf_coll += 1
            if y_m[sel[0]] >= 0.5:
                conf_mitig1 += 1
            if (y_m[sel] >= 0.5).any():
                conf_mitig += 1
            if (y_s[sel] >= 0.5).any():
                conf_safe += 1

            # Closed-Loop Screen-Then-Verify over `sel` (<= top_k candidates)
            ver_calls_total += len(sel)
            safe_cands = [idx for idx in sel if y_nc[idx] >= 0.5]
            if not safe_cands:
                # All shortlisted candidates collapsed under AC check -> fall back to No-Action
                if g["base_collapsed"]:
                    ver_coll += 1
            else:
                # Pick best verified-safe switch (prefer ac_safe > mitigated > no_collapse)
                best_i = max(safe_cands, key=lambda idx: (y_s[idx], y_m[idx], y_nc[idx]))
                if y_nc[best_i] < 0.5:
                    ver_coll += 1
                if y_m[best_i] >= 0.5:
                    ver_mitig += 1
                if y_s[best_i] >= 0.5:
                    ver_safe += 1

    fsr_pct, n_unsafe_scen = compute_scenario_false_safe_rate(graphs, probs_no_collapse, q_safe)
    n = max(n_graphs, 1)
    return {
        "n_graphs": n_graphs,
        "raw_top1_coll_pct": 100.0 * raw_coll / n,
        "raw_top1_mitig_pct": 100.0 * raw_mitig1 / n,
        "raw_topk_mitig_pct": 100.0 * raw_mitig / n,
        "raw_topk_safe_pct": 100.0 * raw_safe / n,
        "raw_ver_coll_pct": 100.0 * raw_ver_coll / n,
        "raw_ver_mitig_pct": 100.0 * raw_ver_mitig / n,
        "conf_top1_coll_pct": 100.0 * conf_coll / n,
        "conf_top1_mitig_pct": 100.0 * conf_mitig1 / n,
        "conf_topk_mitig_pct": 100.0 * conf_mitig / n,
        "conf_topk_safe_pct": 100.0 * conf_safe / n,
        "verified_coll_pct": 100.0 * ver_coll / n,
        "verified_mitig_pct": 100.0 * ver_mitig / n,
        "verified_safe_pct": 100.0 * ver_safe / n,
        "scenario_fsr_pct": round(fsr_pct, 2),
        "n_unsafe_scenarios": n_unsafe_scen,
        "avg_verified_calls": ver_calls_total / n,
        "conf_abstain_pct": 100.0 * conf_abstain / n,
        "avg_shortlist_size": conf_admitted_total / n,
    }
