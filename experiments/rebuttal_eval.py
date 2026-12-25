"""Vectorized supplementary evaluation.

- Thresholds on [0, 1] step 0.01 (101 points); Fmax/Smin are fully vectorized
  (sort + cumsum) instead of the Python double loop in evaluate.py.
- Isotonic projection covers the full test set (multiprocessing), not a 300-protein
  subset.
- OVR / Nonideal-frac are vectorized with the ancestor boolean matrix, reported
  both at the reference threshold (default 0.05) and at each method's Fmax-best
  threshold.
- Two score sources are supported: --tag (checkpoint forward pass) or --scores
  (precomputed score matrix, so external baselines such as homology transfer
  reuse the same metrics).

Usage:
    python experiments/rebuttal_eval.py --tag rr30_seed42 --data-dir data/processed_rr30 \
        --methods none,closure,maxprop,iso --iso-workers 8
    python experiments/rebuttal_eval.py --scores results/rr30/scores_homology.npy \
        --data-dir data/processed_rr30 --methods none,closure,maxprop
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from consistency.go_dag import GODAG                              # noqa: E402
from consistency.isotonic_poset import isotonic_projection         # noqa: E402
from eval.metrics import average_precision                          # noqa: E402

THRESHOLDS = [round(0.01 * i, 2) for i in range(101)]  # [0.00, 1.00] step 0.01
NS_NAMES = ["molecular_function", "biological_process", "cellular_component"]


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- score projection
def maxprop_scores(scores: np.ndarray, desc_idx) -> np.ndarray:
    """true-path propagation: s_p <- max(s_p, max_desc s_c). Vectorized per column,
    equivalent to set closure."""
    out = scores.copy()
    for j, di in enumerate(desc_idx):
        if di:
            np.maximum(out[:, j], scores[:, di].max(axis=1), out=out[:, j])
    return out


# ---------------------------------------------------------------- vectorized metrics
def pooled_fmax(scores: np.ndarray, labels: np.ndarray,
                thresholds=THRESHOLDS):
    """Cross-protein pooled Fmax. scores/labels: (N, L) already trimmed to target
    columns. Returns (Fmax, t*)."""
    s = scores.ravel()
    y = labels.ravel().astype(np.float64)
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    tp_cum = np.cumsum(y[order])
    total_pos = tp_cum[-1] if tp_cum.size else 0.0
    if total_pos <= 0:
        return 0.0, thresholds[0]
    thr = np.asarray(thresholds, dtype=np.float64)
    k = np.searchsorted(-s_sorted, -thr, side="left")      # predicted count per threshold
    tp = tp_cum[np.clip(k - 1, 0, len(tp_cum) - 1)]
    tp = np.where(k > 0, tp, 0.0)
    fp = k - tp
    fn = total_pos - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-9)
    i = int(np.argmax(f1))
    return float(f1[i]), float(thresholds[i])


def smin_per_protein(scores: np.ndarray, labels: np.ndarray, ic_vec: np.ndarray,
                     thresholds=THRESHOLDS) -> float:
    """Same semantics as eval.metrics.smin_single (per-protein min_t sqrt(ru^2+mi^2),
    then averaged), but vectorized. The caller must ensure scores are already
    closure-equivalent (e.g., after maxprop)."""
    n = scores.shape[0]
    thr = np.asarray(thresholds, dtype=np.float64)
    best_sum = 0.0
    for i in range(n):
        s = scores[i]
        y = labels[i]
        order = np.argsort(-s, kind="mergesort")
        s_s = s[order]
        ic_s = ic_vec[order]
        y_s = y[order]
        pred_ic = np.concatenate(([0.0], np.cumsum(ic_s)))
        tp_ic = np.concatenate(([0.0], np.cumsum(ic_s * y_s)))
        tot_true = float(ic_vec[y == 1].sum())
        k = np.searchsorted(-s_s, -thr, side="left")
        tp = tp_ic[k]
        ru = tot_true - tp
        mi = pred_ic[k] - tp
        best_sum += float(np.sqrt(ru * ru + mi * mi).min())
    return best_sum / max(n, 1)


def aupr_mean(scores: np.ndarray, labels: np.ndarray) -> float:
    vals = [average_precision(scores[i], labels[i]) for i in range(scores.shape[0])]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def ovr_at(scores: np.ndarray, t: float, anc_mat: np.ndarray):
    """Vectorized OVR / nonideal-frac via ancestor matrix multiplication.
    anc_mat[j,k]=1 means k is an ancestor of j."""
    P = (scores >= t)
    n_pred = P.sum(axis=1)
    miss = (1.0 - P.astype(np.float32)) @ anc_mat.T     # (N,L) missing ancestor count
    viol = P & (miss > 0)
    denom = np.maximum(n_pred, 1)
    ovr = float((viol.sum(axis=1) / denom).mean())
    nonideal = float((viol.any(axis=1)).mean())
    return ovr, nonideal


# ---------------------------------------------------------------- isotonic
_G = {}


def _iso_init(parent_map, anc_idx, ref_thr):
    _G["parent_map"] = parent_map
    _G["anc_idx"] = anc_idx
    _G["ref_thr"] = ref_thr


def _iso_one(arg):
    pi, s = arg
    pos = {j for j in range(len(s)) if s[j] >= _G["ref_thr"]}
    active = set(pos)
    for j in pos:
        active |= _G["anc_idx"][j]
    active = {j for j in active if j < len(s)}
    values = {j: float(s[j]) for j in active}
    proj = isotonic_projection(values, _G["parent_map"], nodes=list(active))
    return pi, proj


def iso_scores_full(scores: np.ndarray, parent_map, anc_idx, ref_thr: float,
                    workers: int, sample: int | None):
    n = scores.shape[0]
    out = scores.copy()
    idxs = list(range(n)) if sample is None else list(range(min(sample, n)))
    t0 = time.time()
    args = [(pi, scores[pi]) for pi in idxs]
    if workers and workers > 1:
        with Pool(workers, initializer=_iso_init,
                  initargs=(parent_map, anc_idx, ref_thr)) as pool:
            for pi, proj in pool.imap_unordered(_iso_one, args, chunksize=8):
                for j, v in proj.items():
                    out[pi, j] = v
    else:
        _iso_init(parent_map, anc_idx, ref_thr)
        for pi, proj in map(_iso_one, args):
            for j, v in proj.items():
                out[pi, j] = v
    return out, time.time() - t0, len(idxs)


# ---------------------------------------------------------------- main flow
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None, help="checkpoint name (results/checkpoints/{tag}.pt)")
    ap.add_argument("--scores", default=None, help="precomputed score matrix .npy (N,L)")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--methods", default="none,closure,maxprop,iso")
    ap.add_argument("--ref-thr", type=float, default=0.05,
                    help="reference threshold for OVR and isotonic active-set threshold")
    ap.add_argument("--iso-workers", type=int, default=8)
    ap.add_argument("--iso-sample", type=int, default=None, help="debug: project only the first N")
    ap.add_argument("--out", default=None, help="output json path")
    args = ap.parse_args()
    assert args.tag or args.scores, "either --tag or --scores is required"

    out_dir = os.path.join(ROOT, args.data_dir) \
        if not os.path.isabs(args.data_dir) else args.data_dir
    Xte = np.load(os.path.join(out_dir, "emb_test.npy")) if args.tag else None
    Yte = np.load(os.path.join(out_dir, "labels_test.npy"))
    label_list = load_json(os.path.join(out_dir, "label_list.json"))
    dag = load_json(os.path.join(out_dir, "go_dag.json"))
    ic_all = load_json(os.path.join(out_dir, "ic.json"))
    prot_labels = load_json(os.path.join(out_dir, "protein_labels.json"))
    split = load_json(os.path.join(out_dir, "split.json"))

    label2idx = {t: i for i, t in enumerate(label_list)}
    nL = len(label_list)

    # ---- score matrix ----
    if args.scores:
        scores = np.load(args.scores)
        assert scores.shape == Yte.shape, \
            f"scores{scores.shape} and labels{Yte.shape} mismatch"
    else:
        import torch
        import yaml
        from models.classifier import FunctionClassifier
        with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
            mcfg = yaml.safe_load(f)["model"]
        model = FunctionClassifier(Xte.shape[1], Yte.shape[1],
                                   mcfg["hidden_dim"], mcfg["dropout"])
        model.cuda()
        model.load_state_dict(torch.load(
            os.path.join(ROOT, "results/checkpoints", args.tag + ".pt")))
        model.eval()
        with torch.no_grad():
            logits = []
            for i in range(0, Xte.shape[0], 256):
                x = torch.from_numpy(Xte[i:i + 256]).float().cuda()
                logits.append(model(x).cpu())
            scores = torch.sigmoid(torch.cat(logits, 0)).numpy()
    n = scores.shape[0]
    print(f"[rebuttal] proteins={n} labels={nL} methods={args.methods}")

    # ---- ancestor / descendant structure ----
    gdag = GODAG.from_edges([tuple(e) for e in dag["edges"]])
    anc_idx = [{label2idx[a] for a in gdag.ancestors(t) if a in label2idx}
               for t in label_list]
    desc_idx = [[label2idx[d] for d in gdag.descendants(t) if d in label2idx]
                for t in label_list]
    parent_map = {label2idx[c]: [label2idx[p] for p in dag["parents"].get(c, [])
                                 if p in label2idx] for c in label_list}
    # ancestor boolean matrix (for OVR; L^2 float32 ~ 170MB @6.5k)
    anc_mat = np.zeros((nL, nL), dtype=np.float32)
    for j in range(nL):
        if anc_idx[j]:
            anc_mat[j, list(anc_idx[j])] = 1.0

    # ---- namespace columns ----
    namespaces = dag["namespaces"]
    ns_cols = {ns: [j for j in range(nL) if namespaces.get(label_list[j]) == ns]
               for ns in NS_NAMES}

    # ---- training counts (long-tail binning) ----
    train_counts = np.zeros(nL)
    for a in split["train"]:
        for g in prot_labels.get(a, []):
            j = label2idx.get(g)
            if j is not None:
                train_counts[j] += 1

    # ---- per-method projection ----
    methods = [m.strip() for m in args.methods.split(",")]
    projected = {"none": scores}
    if "closure" in methods or "maxprop" in methods:
        mp = maxprop_scores(scores, desc_idx)      # closure and maxprop are score-equivalent
        projected["closure"] = mp
        projected["maxprop"] = mp
    iso_runtime = None
    if "iso" in methods:
        iso, iso_runtime, n_iso = iso_scores_full(
            scores, parent_map, anc_idx, args.ref_thr,
            args.iso_workers, args.iso_sample)
        projected["iso"] = iso
        print(f"[iso] projected {n_iso} proteins on the full test set, elapsed {iso_runtime:.1f}s")

    # ---- metrics ----
    results = {}
    for name, sc in projected.items():
        if name not in methods:
            continue
        per_ns = {}
        for ns in NS_NAMES:
            cols = ns_cols[ns]
            if not cols:
                continue
            cols = np.array(cols)
            fmax, fmax_t = pooled_fmax(sc[:, cols], Yte[:, cols])
            au = aupr_mean(sc[:, cols], Yte[:, cols])
            # Smin: predicted-set closure (maxprop score-equivalent), restricted to the ns subgraph
            sub_anc = desc_idx
            sc_closed = maxprop_scores(sc, sub_anc)[:, cols] if name == "none" \
                else sc[:, cols]
            ic_vec = np.array([ic_all.get(label_list[j], 1.0) for j in cols])
            sm = smin_per_protein(sc_closed, Yte[:, cols], ic_vec)
            per_ns[ns] = {"Fmax": fmax, "Fmax_threshold": fmax_t,
                          "AUPR": au, "Smin": sm}
        # long tail
        lt = {}
        for lname, pct in [("head", 67), ("tail", 33)]:
            thr_c = np.percentile(train_counts, pct)
            cols = np.where(train_counts >= thr_c)[0] if lname == "head" \
                else np.where(train_counts < thr_c)[0]
            if len(cols):
                lt[lname] = pooled_fmax(sc[:, cols], Yte[:, cols])[0]
        # order consistency
        ovr_ref, nif_ref = ovr_at(sc, args.ref_thr, anc_mat)
        mf_t = per_ns.get("molecular_function", {}).get("Fmax_threshold", args.ref_thr)
        ovr_opt, nif_opt = ovr_at(sc, mf_t, anc_mat)
        results[name] = {"per_namespace": per_ns, "longtail_fmax": lt,
                         "OVR@ref": ovr_ref, "nonideal@ref": nif_ref,
                         "OVR@fmax_t": ovr_opt, "nonideal@fmax_t": nif_opt}

    res = {"tag": args.tag, "scores": args.scores, "data_dir": args.data_dir,
           "n_proteins": n, "n_labels": nL, "thresholds": THRESHOLDS,
           "ref_thr": args.ref_thr, "iso_runtime_s": iso_runtime,
           "methods": results}
    out_path = args.out or os.path.join(
        ROOT, "results", f"rebuttal_{args.tag or os.path.basename(args.scores)}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2)[:4000])
    print(f"[done] results written to {out_path}")


if __name__ == "__main__":
    main()
