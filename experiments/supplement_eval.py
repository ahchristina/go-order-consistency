"""Supplementary evaluation: add max-propagation post-processing and recompute
Fmax / AUPR / Smin from the projected scores.

Usage (from the project root):
    python experiments/supplement_eval.py --tag baseline
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.classifier import FunctionClassifier                          # noqa: E402
from consistency.go_dag import GODAG                                      # noqa: E402
from consistency.isotonic_poset import isotonic_projection                 # noqa: E402
from eval.metrics import (                                                 # noqa: E402
    average_precision, smin_single, order_consistency, protein_nonideal_fraction,
)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def max_propagation(scores: np.ndarray, gdag: GODAG,
                    label_list, label2idx) -> np.ndarray:
    """Standard true-path propagation: s_p <- max(s_p, max_desc s_c).

    For each label take the maximum over itself and all descendants (restricted
    to the label space). Returns projected scores with the same shape as scores.
    Complexity O(N*L*desc).
    """
    out = scores.copy()
    for j, term in enumerate(label_list):
        desc = gdag.descendants(term)
        desc_idx = [label2idx[d] for d in desc if d in label2idx]
        if desc_idx:
            out[:, j] = np.maximum(out[:, j], scores[:, desc_idx].max(axis=1))
    return out


def ancestor_projection(scores: np.ndarray, gdag: GODAG,
                        label_list, label2idx) -> np.ndarray:
    """Score form of ancestor closure: raise each label to the maximum of its
    descendant scores (complete the parent side).

    Note: closure is a set operation; here it is expressed with max-propagation
    scores (L_infty elevation), so thresholded closure equals the set closure.
    The two are equivalent at thresholding time.
    """
    return max_propagation(scores, gdag, label_list, label2idx)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="checkpoint name, e.g. baseline")
    ap.add_argument("--iso-sample", type=int, default=300,
                    help="isotonic subset size (consistent with evaluate.py)")
    args = ap.parse_args()

    with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    dcfg, ecc, mcfg, cc = cfg["data"], cfg["eval"], cfg["model"], cfg["consistency"]
    out = os.path.join(ROOT, dcfg["processed_dir"])
    thresholds = [float(t) for t in cc["thresholds"]]

    Xte = np.load(os.path.join(out, "emb_test.npy"))
    Yte = np.load(os.path.join(out, "labels_test.npy"))
    label_list = load_json(os.path.join(out, "label_list.json"))
    dag = load_json(os.path.join(out, "go_dag.json"))
    ic_all = load_json(os.path.join(out, "ic.json"))
    prot_labels = load_json(os.path.join(out, "protein_labels.json"))
    split = load_json(os.path.join(out, "split.json"))

    gdag = GODAG.from_edges(dag["edges"])
    label2idx = {t: i for i, t in enumerate(label_list)}
    nL = len(label_list)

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
        scores = torch.sigmoid(torch.cat(logits, 0)).numpy()   # (N, L)

    n = scores.shape[0]
    print(f"[supp] tag={args.tag} proteins={n} labels={nL}")

    # ---------------- score projection for the three post-processing methods ----------------
    projected = {
        "none":    scores,
        "closure": ancestor_projection(scores, gdag, label_list, label2idx),
        "maxprop": max_propagation(scores, gdag, label_list, label2idx),
    }
    # isotonic projection is applied to the subset only (same as evaluate.py);
    # the rest keeps raw scores. The parent_map must be keyed by index to match
    # the value key type; otherwise monotonicity constraints match no edge and the
    # projection degenerates to the raw scores.
    parent_map_idx = {}
    for ci, term in enumerate(label_list):
        parent_map_idx[ci] = [label2idx[p] for p in dag["parents"].get(term, [])
                              if p in label2idx]
    sample = list(range(min(args.iso_sample, n)))
    iso_proj = {}
    ref_thr = thresholds[0]
    def anc_idx(j):
        return {label2idx[a] for a in gdag.ancestors(label_list[j])
                if a in label2idx}
    for pi in sample:
        s = scores[pi]
        pos = {j for j in range(nL) if s[j] >= ref_thr}
        active = set(pos)
        for j in pos:
            active |= anc_idx(j)
        active = {j for j in active if j < nL}
        values = {j: float(s[j]) for j in active}
        iso_proj[pi] = isotonic_projection(values, parent_map_idx, nodes=list(active))
    # isotonic score matrix: projected scores on the subset, raw scores elsewhere
    iso_scores = scores.copy()
    for pi in sample:
        for j, val in iso_proj.get(pi, {}).items():
            iso_scores[pi, j] = val
    projected["iso"] = iso_scores

    # ---------------- namespaces ----------------
    namespaces = dag["namespaces"]
    ns_of = {label2idx[t]: namespaces.get(t) for t in label_list}
    ns_names = ["molecular_function", "biological_process", "cellular_component"]
    ns_cols = {ns: [j for j in range(nL) if ns_of.get(j) == ns] for ns in ns_names}

    def pooled_fmax(sc, ns_col):
        best_f, best_t = 0.0, None
        for t in thresholds:
            tp = fp = fn = 0.0
            for pi in range(n):
                pred = {j for j in ns_col if sc[pi, j] >= t}
                lab = {j for j in ns_col if Yte[pi, j] == 1}
                tp += len(pred & lab)
                fp += len(pred - lab)
                fn += len(lab - pred)
            p = tp / (tp + fp + 1e-9)
            r = tp / (tp + fn + 1e-9)
            if p + r > 0:
                f = 2 * p * r / (p + r)
                if f > best_f:
                    best_f, best_t = f, t
        return best_f, best_t

    # training counts (long-tail binning)
    train_counts = {t: 0 for t in label_list}
    for a in split["train"]:
        for g in prot_labels.get(a, []):
            if g in train_counts:
                train_counts[g] += 1
    counts = np.array([train_counts[t] for t in label_list], float)

    results = {}
    for pname, sc in projected.items():
        per_ns = {}
        for ns in ns_names:
            cols = ns_cols[ns]
            if not cols:
                continue
            fmax, _ = pooled_fmax(sc, cols)
            # AUPR computed on projected scores
            au = [average_precision(sc[pi, cols], Yte[pi, cols]) for pi in range(n)]
            au = [x for x in au if not np.isnan(x)]
            # Smin (projected scores + ancestor closure, CAFA definition)
            keep_terms = [label_list[j] for j in cols]
            keep_set = set(keep_terms)
            sub = [(p, c) for p, c in dag["edges"] if p in keep_set and c in keep_set]
            sub_dag = GODAG.from_edges(sub)
            ic_sub = {t: ic_all.get(t, 1.0) for t in keep_terms}
            sm = [smin_single(sc[pi, cols], Yte[pi, cols], keep_terms,
                              sub_dag.ancestors, ic_sub, thresholds)
                  for pi in range(n)]
            per_ns[ns] = {"Fmax": float(fmax), "AUPR": float(np.mean(au)),
                          "Smin": float(np.mean(sm))}
        # long-tail Fmax (projected scores)
        lt = {}
        for name, thr in [("head", np.percentile(counts, 67)),
                          ("tail", np.percentile(counts, 33))]:
            cols = np.where(counts >= thr if name == "head" else counts < thr)[0]
            if len(cols):
                lt[name] = float(pooled_fmax(sc, list(cols))[0])
        # order consistency (thresholded projected scores)
        pred_sets = [{j for j in range(nL) if sc[pi, j] >= ref_thr}
                     for pi in range(n)]
        ovr, _ = order_consistency(pred_sets, anc_idx)
        nif = protein_nonideal_fraction(pred_sets, anc_idx)
        results[pname] = {"per_namespace": per_ns, "OVR": float(ovr),
                          "nonideal_frac": float(nif), "longtail_fmax": lt}

    res = {"tag": args.tag, "n_proteins": n, "thresholds": thresholds,
           "methods": results}
    outdir = os.path.join(ROOT, ecc["out_dir"])
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"metrics_supplement_{args.tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"[done] results written to {path}")


if __name__ == "__main__":
    main()
