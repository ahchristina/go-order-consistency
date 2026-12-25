"""Homology transfer baseline (CAFA-standard BLAST-style baseline).

Method: MMseqs2 search test vs train; take the hit with the highest bitscore
per query and transfer all its labels, scored by identity/100.

Usage:
    python experiments/homology_baseline.py --mmseqs <path> \
        --data-dir data/processed_rr30 --out results/rr30/scores_homology.npy
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_fasta(accs, proteins, path):
    with open(path, "w", encoding="utf-8") as f:
        for a in accs:
            seq = proteins[a]
            f.write(f">{a}\n")
            for i in range(0, len(seq), 60):
                f.write(seq[i:i + 60] + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmseqs", required=True)
    ap.add_argument("--data-dir", default="data/processed_rr30")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_dir = os.path.join(ROOT, args.data_dir) \
        if not os.path.isabs(args.data_dir) else args.data_dir
    proteins = load_json(os.path.join(out_dir, "proteins.json"))
    prot_labels = load_json(os.path.join(out_dir, "protein_labels.json"))
    label_list = load_json(os.path.join(out_dir, "label_list.json"))
    split = load_json(os.path.join(out_dir, "split.json"))
    label2idx = {t: i for i, t in enumerate(label_list)}

    train, test = split["train"], split["test"]
    Yte = np.load(os.path.join(out_dir, "labels_test.npy"))
    scores = np.zeros((len(test), len(label_list)), dtype=np.float64)

    with tempfile.TemporaryDirectory() as wd:
        q_fa = os.path.join(wd, "query.fasta")
        t_fa = os.path.join(wd, "target.fasta")
        write_fasta(test, proteins, q_fa)
        write_fasta(train, proteins, t_fa)
        res_prefix = os.path.join(wd, "res")
        tmp = os.path.join(wd, "tmp")
        cmd = [args.mmseqs, "easy-search", q_fa, t_fa,
               res_prefix + ".m8", tmp]
        print("[mmseqs]", " ".join(cmd))
        subprocess.run(cmd, check=True)

        # m8: qid tid pident alen mism gap qstart qend tstart tend evalue bits
        best = {}  # qid -> (bits, tid, pident)
        with open(res_prefix + ".m8", "r", encoding="utf-8") as f:
            for line in f:
                c = line.rstrip("\n").split("\t")
                if len(c) < 12:
                    continue
                qid, tid, pident, bits = c[0], c[1], float(c[2]), float(c[11])
                if qid not in best or bits > best[qid][0]:
                    best[qid] = (bits, tid, pident)

    n_hit = 0
    for i, qid in enumerate(test):
        hit = best.get(qid)
        if hit is None:
            continue
        n_hit += 1
        _, tid, pident = hit
        for g in prot_labels.get(tid, []):
            j = label2idx.get(g)
            if j is not None:
                scores[i, j] = max(scores[i, j], pident / 100.0)
    print(f"[homology] hits {n_hit}/{len(test)} test proteins "
          f"(empty prediction when no hit)")

    out = args.out or os.path.join(ROOT, "results",
                                   f"scores_homology_{os.path.basename(out_dir)}.npy")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.save(out, scores)
    assert scores.shape == Yte.shape
    print(f"[done] score matrix {scores.shape} saved to {out}")


if __name__ == "__main__":
    main()
