"""Isotonic regression on the GO DAG (partial order) and order-ideal projection.

Core idea: if predicted scores are monotone, score(parent) >= score(child) on
every parent->child edge, then for any threshold theta the set
{term : score(term) >= theta} is automatically an order ideal. Projecting an
arbitrary raw score vector onto the monotone feasible set (poset isotonic
regression), followed by thresholding, therefore guarantees order consistency.

Two methods are provided:
1. isotonic_projection: solve min 0.5||x-y||^2 s.t. x[parent]>=x[child] on the
   partial order (convex QP via scipy SLSQP), returning the monotone scores.
2. project_to_order_ideal: cheaper order-ideal projection on raw scores via
   ancestor closure; it does not re-monotonize scores, it completes ancestors
   after thresholding.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Set, Tuple

import numpy as np


def isotonic_projection(
    values: Dict[str, float],
    parent_map: Dict[str, List[str]],
    nodes: Iterable[str] | None = None,
    tol: float = 1e-6,
) -> Dict[str, float]:
    """Poset isotonic regression.

    min_{x} 0.5 * ||x - y||^2   s.t.  x[parent] >= x[child]  (for every edge)

    values    : dict {node: raw score}
    parent_map: dict {child: [parent, ...]} enforcing x[parent] >= x[child]
    nodes     : node set participating in the projection (defaults to values keys)
    returns the projected score dict.
    """
    if nodes is None:
        nodes = list(values.keys())
    names = list(dict.fromkeys(nodes))
    idx = {n: i for i, n in enumerate(names)}
    y = np.array([values[n] for n in names], dtype=float)

    # Collect constraints: each child's parents inside the projection set must be >= child
    rows: List[List[int]] = []
    for child in names:
        for p in parent_map.get(child, []):
            if p in idx:
                rows.append([idx[p], idx[child]])
    if not rows:
        return dict(zip(names, y))

    import scipy.optimize as opt

    A = np.zeros((len(rows), len(names)), dtype=float)
    for r, (pi, ci) in enumerate(rows):
        A[r, pi] = 1.0
        A[r, ci] = -1.0

    def fun(x: np.ndarray) -> float:
        d = x - y
        return float(0.5 * d @ d)

    def jac(x: np.ndarray) -> np.ndarray:
        return x - y

    lin = opt.LinearConstraint(A, lb=0.0, ub=np.inf)
    x0 = y.copy()

    def feasible(x: np.ndarray) -> bool:
        return bool(np.all(A @ x >= -1e-6))

    # Try solvers in order, keep the first feasible solution (the poset isotonic
    # problem is a convex QP, so KKT implies the global optimum).
    best = None
    for method in ("trust-constr", "SLSQP", "L-BFGS-B"):
        try:
            res = opt.minimize(
                fun, x0.copy(), jac=jac, constraints=[lin],
                method=method,
                options={"maxiter": 8000, "disp": False},
            )
            x = np.asarray(res.x, dtype=float)
            if feasible(x):
                if best is None or fun(x) < fun(best):
                    best = x
        except Exception:
            continue
    if best is not None:
        return dict(zip(names, best))
    # Fallback: alternating projection.
    return _project_iterative(y, rows, names)


def _project_iterative(
    y: np.ndarray, rows: List[List[int]], names: List[str],
    max_iter: int = 2000, tol: float = 1e-7,
) -> Dict[str, float]:
    """Simple alternating projection onto the monotone constraints: repeatedly
    average the two ends of a violated edge (Dykstra-style).

    Note: this is an engineering fallback implementation; for tree-like posets
    it converges to an approximate optimum. Use the QP solver in normal runs.
    """
    x = y.copy()
    n = len(y)
    # Edge list (parent_idx, child_idx)
    edges = [(r[0], r[1]) for r in rows]
    for _ in range(max_iter):
        maxv = 0.0
        for pi, ci in edges:
            if x[pi] < x[ci]:
                avg = 0.5 * (x[pi] + x[ci])
                diff = x[ci] - avg
                x[pi] = avg
                x[ci] = avg
                if diff > maxv:
                    maxv = diff
        if maxv < tol:
            break
    return dict(zip(names, x))


def project_to_order_ideal(
    scores: Dict[str, float],
    threshold: float,
    terms: Iterable[str],
    ancestor_fn: Callable[[str], Set[str]],
) -> Tuple[Set[str], Dict[str, float]]:
    """Ancestor-closure order-ideal projection on raw scores (cheap method).

    Take terms with score >= threshold as positives, then complete all their
    ancestors. Returns (order-ideal label set, projected scores).
    """
    positives = {t for t in terms if scores.get(t, 0.0) >= threshold}
    closed = set(positives)
    for t in positives:
        closed |= ancestor_fn(t)
    proj = dict(scores)
    for t in closed:
        proj[t] = max(proj.get(t, 0.0), threshold)
    return closed, proj
