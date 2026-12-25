"""Evaluation: method-aware, cross-protein pooled Fmax / AUPR / Smin and
order-consistency metrics (OVR, ACR), with long-tail analysis.

Post-processing methods (applied at thresholding time, kept comparable):
    none      raw thresholding (baseline, may be a non-ideal set)
    closure   thresholding + ancestor closure (ensures order ideal)
    iso       thresholding + poset isotonic projection (on the sampled subset)

Note: Fmax/Smin are method-aware (the predicted set follows the chosen method);
AUPR reflects the ranking ability of the base model scores (method-independent).
OVR/ACR measure how close the predicted sets are to order ideals.
"""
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
    average_precision, smin_single, order_consistency,
    protein_nonideal_fraction,
)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--post", default="closure", choices=["none", "closure", "iso"])
    ap.add_argument("--iso-sample", type=int, default=300)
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
    print(f"[eval] tag={args.tag} post={args.post} proteins={n} labels={nL}")

    # ---------- method-aware predicted sets: pred[i][t] is a set of label indices ----------
    ref_thr = thresholds[0]
    # ancestor index cache (used for closure / active set)
    def anc_idx(j):
        return {label2idx[a] for a in gdag.ancestors(label_list[j])
                if a in label2idx}

    # pre-project isotonic (on the sampled subset, once on the active set at the reference threshold)
    iso_proj = None
    if args.post == "iso":
        iso_proj = {}
        parent_map = {label2idx[c]: [label2idx[p] for p in dag["parents"].get(c, [])
                          if p in label2idx] for c in label_list}
        sample = list(range(min(args.iso_sample, n)))
        for pi in sample:
            s = scores[pi]
            pos = {j for j in range(nL) if s[j] >= ref_thr}
            active = set(pos)
            for j in pos:
                active |= anc_idx(j)
            active = {j for j in active if j < nL}
            values = {j: float(s[j]) for j in active}
            proj = isotonic_projection(values, parent_map, nodes=list(active))
            iso_proj[pi] = proj

    def method_pred(pi, t):
        s = scores[pi]
        if args.post == "iso":
            proj = iso_proj.get(pi)
            if proj is None:
                return {j for j in range(nL) if s[j] >= t}
            return {j for j in proj if proj[j] >= t}
        pos = {j for j in range(nL) if s[j] >= t}
        if args.post == "closure":
            closed = set(pos)
            for j in pos:
                closed |= anc_idx(j)
            return closed
        return pos

    # ---------- pooled Fmax (cross-protein) by namespace ----------
    namespaces = dag["namespaces"]
    ns_of = {label2idx[t]: namespaces.get(t) for t in label_list}
    ns_names = ["molecular_function", "biological_process", "cellular_component"]

    def pooled_fmax(ns_col):
        """ns_col: list of label indices under this namespace."""
        best_f, best_t = 0.0, None
        for t in thresholds:
            tp = fp = fn = 0.0
            for pi in range(n):
                pred = method_pred(pi, t) & set(ns_col)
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

    ns_cols = {ns: [j for j in range(nL) if ns_of.get(j) == ns] for ns in ns_names}
    results = {}
    for ns in ns_names:
        cols = ns_cols[ns]
        if not cols:
            continue
        fmax, fmax_t = pooled_fmax(cols)
        # AUPR (base scores, method-independent)
        au = [average_precision(scores[pi, cols], Yte[pi, cols]) for pi in range(n)]
        au = [x for x in au if not np.isnan(x)]
        # Smin (method-aware; closure is built into smin_single)
        keep_terms = [label_list[j] for j in cols]
        keep_set = set(keep_terms)
        sub = [(p, c) for p, c in dag["edges"] if p in keep_set and c in keep_set]
        sub_dag = GODAG.from_edges(sub)
        ic_sub = {t: ic_all.get(t, 1.0) for t in keep_terms}
        sm = [smin_single(scores[pi, cols], Yte[pi, cols], keep_terms,
                          sub_dag.ancestors, ic_sub, thresholds) for pi in range(n)]
        results[ns] = {"Fmax": float(fmax), "Fmax_threshold": float(fmax_t),
                       "AUPR": float(np.mean(au)), "Smin": float(np.mean(sm))}

    # ---------- order consistency (full-label predicted sets, reference threshold) ----------
    pred_sets = [method_pred(pi, ref_thr) for pi in range(n)]
    ovr, acr = order_consistency(pred_sets, anc_idx)
    nif = protein_nonideal_fraction(pred_sets, anc_idx)

    # ---------- long-tail Fmax (bin by training count) ----------
    train_counts = {t: 0 for t in label_list}
    for a in split["train"]:
        for g in prot_labels.get(a, []):
            if g in train_counts:
                train_counts[g] += 1
    counts = np.array([train_counts[t] for t in label_list], float)
    longtail = {}
    for name, thr in [("head", np.percentile(counts, 67)),
                      ("tail", np.percentile(counts, 33))]:
        cols = np.where(counts >= thr if name == "head" else counts < thr)[0]
        if len(cols) == 0:
            continue
        longtail[name] = float(pooled_fmax(list(cols))[0])

    res = {"tag": args.tag, "post": args.post, "n_proteins": n,
           "thresholds": thresholds, "per_namespace": results,
           "OVR": float(ovr), "ACR": float(acr),
           "nonideal_frac": float(nif), "longtail_fmax": longtail}
    outdir = os.path.join(ROOT, ecc["out_dir"])
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"metrics_{args.tag}_{args.post}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"[done] results written to {path}")


if __name__ == "__main__":
    main()
