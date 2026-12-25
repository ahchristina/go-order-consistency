"""Pure-Python alternative homology transfer baseline (when MMseqs2 is unavailable).

Same interface and output as homology_baseline.py: best-hit annotation
transfer test-vs-train. Pre-filter: 3-mer binary Jaccard (scipy sparse matrix
multiplication, vectorized) yields candidates; exact min-sum rescoring;
banded NW confirms identity; the highest-identity hit is kept. A hit below
--min-hit-id (default 0.25) is treated as no hit (empty prediction).

Usage:
    python experiments/homology_py.py --data-dir data/processed_rr30 \
        --out results/rr30/scores_homology.npy
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.cluster_py import banded_nw_identity, seq_kmers, K


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def word_to_int():
    AA = "ACDEFGHIKLMNPQRSTVWY"
    table = {}
    for a in AA:
        for b in AA:
            for c in AA:
                table[(a + b + c).encode()] = len(table)
    return table


def kmer_binary(seq_b: bytes, table) -> np.ndarray:
    idx = sorted({table[seq_b[i:i + K]] for i in range(len(seq_b) - K + 1)
                  if seq_b[i:i + K] in table})
    return np.array(idx, dtype=np.int32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed_rr30")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-hit-id", type=float, default=0.25)
    ap.add_argument("--top-bin", type=int, default=30, help="binary pre-filter candidate count")
    ap.add_argument("--top-nw", type=int, default=8, help="NW confirmation count")
    args = ap.parse_args()

    out_dir = os.path.join(ROOT, args.data_dir) \
        if not os.path.isabs(args.data_dir) else args.data_dir
    proteins = load_json(os.path.join(out_dir, "proteins.json"))
    prot_labels = load_json(os.path.join(out_dir, "protein_labels.json"))
    label_list = load_json(os.path.join(out_dir, "label_list.json"))
    split = load_json(os.path.join(out_dir, "split.json"))
    label2idx = {t: i for i, t in enumerate(label_list)}
    train, test = split["train"], split["test"]

    table = word_to_int()
    print(f"[homology-py] train={len(train)} test={len(test)}")

    # ---- training-set 3-mer binary sparse matrix ----
    t0 = time.time()
    rows, cols, data = [], [], []
    train_kc = []      # exact Counter (for rescoring)
    train_seqs = []
    train_bin = []
    for r, a in enumerate(train):
        sb = proteins[a].encode()
        train_seqs.append(sb)
        kc = seq_kmers(sb)
        train_kc.append(kc)
        bin_idx = kmer_binary(sb, table)
        train_bin.append(bin_idx)
        rows.extend([r] * len(bin_idx))
        cols.extend(bin_idx.tolist())
    data = [1] * len(rows)
    B = csr_matrix((data, (rows, cols)),
                   shape=(len(train), len(table)), dtype=np.int32)
    print(f"  index built in {time.time()-t0:.0f}s")

    scores = np.zeros((len(test), len(label_list)), dtype=np.float64)
    n_hit = n_align = 0
    t0 = time.time()
    for qi, qacc in enumerate(test):
        qb = proteins[qacc].encode()
        q_idx = kmer_binary(qb, table)
        if len(q_idx) == 0:
            continue
        qv = csr_matrix((np.ones(len(q_idx), dtype=np.int32),
                         (np.zeros(len(q_idx), dtype=np.int32), q_idx)),
                        shape=(1, len(table)), dtype=np.int32)
        shared = (qv @ B.T).toarray().ravel()
        if shared.max() == 0:
            continue
        cand = np.argpartition(-shared, min(args.top_bin, len(train) - 1)
                               )[:args.top_bin]
        # exact min-sum rescoring
        qc = seq_kmers(qb)
        est = []
        for r in cand:
            if shared[r] == 0:
                continue
            s = sum(min(v, train_kc[r].get(w, 0)) for w, v in qc.items())
            est.append((s, r))
        est.sort(reverse=True)
        # NW confirmation of the top candidates
        best_id, best_r = 0.0, None
        for s, r in est[:args.top_nw]:
            n_align += 1
            band = max(40, abs(len(train_seqs[r]) - len(qb)) + 10)
            ident = banded_nw_identity(qb, train_seqs[r], band=band)
            if ident > best_id:
                best_id, best_r = ident, r
        if best_r is not None and best_id >= args.min_hit_id:
            n_hit += 1
            for g in prot_labels.get(train[best_r], []):
                j = label2idx.get(g)
                if j is not None:
                    scores[qi, j] = max(scores[qi, j], best_id)
        if (qi + 1) % 500 == 0:
            el = time.time() - t0
            print(f"  {qi+1}/{len(test)} hits={n_hit} alignments={n_align} "
                  f"elapsed={el:.0f}s ETA={el/(qi+1)*(len(test)-qi-1):.0f}s")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.save(args.out, scores)
    print(f"[done] hits {n_hit}/{len(test)}, score matrix {scores.shape} -> {args.out}, "
          f"alignments {n_align}, elapsed {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
