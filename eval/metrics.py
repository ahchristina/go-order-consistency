"""Evaluation metrics: Fmax / AUPR / Smin and order-consistency metrics (OVR, ACR).

- Fmax, AUPR, Smin: standard CAFA metrics (Smin is the hierarchical semantic
  distance).
- Order-Violation Rate (OVR) and Ancestor-Consistency Rate (ACR): measure
  whether a predicted label set is an order ideal. Under an ideal prediction,
  OVR = 0 and ACR = 1.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Sequence, Set

import numpy as np

EPS = 1e-9


# ---------------------------------------------------------------- standard metrics

def fmax_thresholded(
    scores: np.ndarray, labels: np.ndarray, thresholds: Sequence[float],
) -> Tuple[float, float]:
    """Sweep thresholds and return (Fmax, best threshold). scores/labels are 1D arrays."""
    best_f, best_t = 0.0, thresholds[0]
    for t in thresholds:
        pred = (np.asarray(scores, float) >= t).astype(float)
        tp = float((pred * labels).sum())
        fp = float((pred * (1 - labels)).sum())
        fn = float(((1 - pred) * labels).sum())
        prec = tp / (tp + fp + EPS)
        rec = tp / (tp + fn + EPS)
        if prec + rec > EPS:
            f = 2 * prec * rec / (prec + rec)
            if f > best_f:
                best_f, best_t = f, t
    return best_f, best_t


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUPR (equivalent to sklearn average_precision_score)."""
    s = np.asarray(scores, float)
    l = np.asarray(labels, float)
    npos = l.sum()
    if npos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    l = l[order]
    tp = np.cumsum(l)
    prec = tp / np.arange(1, len(s) + 1)
    return float((prec * l).sum() / npos)


def compute_information_content(
    term_counts: Dict[str, int], total_proteins: int,
) -> Dict[str, float]:
    """IC(term) = -log(p(term)), p(term) = fraction of proteins carrying the annotation."""
    ic: Dict[str, float] = {}
    for term, c in term_counts.items():
        p = max(c, 1) / max(total_proteins, 1)
        ic[term] = -np.log(p)
    return ic


def smin_single(
    score_vec: Sequence[float],
    label_vec: Sequence[float],
    terms: List[str],
    ancestors_of: Callable[[str], Set[str]],
    ic: Dict[str, float],
    thresholds: Sequence[float],
) -> float:
    """CAFA-style Smin for one protein: min_t sqrt(RU(t)^2 + MI(t)^2).

    RU = missing information, MI = false-positive information; the predicted set
    is ancestor-closed first.
    """
    best = float("inf")
    for t in thresholds:
        closed: Set[str] = set()
        for i, s in enumerate(score_vec):
            if s >= t:
                closed.add(terms[i])
        # ancestor closure (order ideal)
        for term in list(closed):
            closed |= ancestors_of(term)
        ru, mi = 0.0, 0.0
        for i, term in enumerate(terms):
            w = ic.get(term, 0.0)
            if label_vec[i] == 1 and term not in closed:
                ru += w
            elif label_vec[i] == 0 and term in closed:
                mi += w
        val = np.sqrt(ru * ru + mi * mi)
        if val < best:
            best = val
    return best


# ------------------------------------------------------------- order-consistency

def order_consistency(
    predicted_sets: Iterable[Set[str]],
    ancestors_of: Callable[[str], Set[str]],
) -> Tuple[float, float]:
    """Return (OVR, ACR).

    OVR (Order-Violation Rate): fraction of predicted positives whose ancestors
    are not fully included (mean).
    ACR (Ancestor-Consistency Rate): fraction of predicted positives whose
    ancestors are all included (mean).
    Under an ideal prediction, OVR = 0 and ACR = 1.
    """
    ovr_vals, acr_vals = [], []
    for ps in predicted_sets:
        ps = set(ps)
        if not ps:
            continue  # empty set has no violation
        consistent = 0
        for node in ps:
            if ancestors_of(node).issubset(ps):
                consistent += 1
        acr_vals.append(consistent / len(ps))
        ovr_vals.append(1.0 - consistent / len(ps))
    if not ovr_vals:
        return 0.0, 1.0
    return float(np.mean(ovr_vals)), float(np.mean(acr_vals))


def protein_nonideal_fraction(
    predicted_sets: Iterable[Set[str]], ancestors_of: Callable[[str], Set[str]],
) -> float:
    """Fraction of proteins whose predicted set is not an order ideal."""
    bad = 0
    total = 0
    for ps in predicted_sets:
        ps = set(ps)
        total += 1
        ok = True
        for node in ps:
            if not ancestors_of(node).issubset(ps):
                ok = False
                break
        if not ok:
            bad += 1
    return bad / max(total, 1)
