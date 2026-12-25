"""Aggregate multi-seed rebuttal_eval results into mean +/- std.

Usage:
    python experiments/aggregate_seeds.py results/rr30/rebuttal_rr30_seed*.json \
        --out results/rr30/aggregate_baseline.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

NS = ["molecular_function", "biological_process", "cellular_component"]
METRICS_NS = ["Fmax", "AUPR", "Smin"]
METRICS_TOP = ["OVR@ref", "nonideal@ref", "OVR@fmax_t", "nonideal@fmax_t"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files = []
    for p in args.patterns:
        files.extend(glob.glob(p))
    files = sorted(set(files))
    assert files, "no input files found"

    runs = [json.load(open(f, encoding="utf-8")) for f in files]
    methods = list(runs[0]["methods"].keys())

    def agg(vals):
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))
                if len(vals) > 1 else 0.0, "n": len(vals),
                "values": [round(float(v), 4) for v in vals]}

    out = {"files": [os.path.basename(f) for f in files], "methods": {}}
    for m in methods:
        entry = {"per_namespace": {}, "longtail_fmax": {}}
        for ns in NS:
            per = {}
            for met in METRICS_NS:
                vals = [r["methods"][m]["per_namespace"][ns][met]
                        for r in runs if ns in r["methods"][m].get("per_namespace", {})]
                if vals:
                    per[met] = agg(vals)
            if per:
                entry["per_namespace"][ns] = per
        for lt in ("head", "tail"):
            vals = [r["methods"][m]["longtail_fmax"][lt]
                    for r in runs if lt in r["methods"][m].get("longtail_fmax", {})]
            if vals:
                entry["longtail_fmax"][lt] = agg(vals)
        for met in METRICS_TOP:
            vals = [r["methods"][m][met] for r in runs if met in r["methods"][m]]
            if vals:
                entry[met] = agg(vals)
        out["methods"][m] = entry

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # print a summary of the aggregated results
    for m in methods:
        print(f"--- {m} ---")
        for ns in NS:
            per = out["methods"][m]["per_namespace"].get(ns, {})
            if "Fmax" in per:
                f = per["Fmax"]
                print(f"  {ns[:2]} Fmax = {f['mean']:.3f} ± {f['std']:.3f}")
        for met in ("OVR@ref", "nonideal@ref"):
            v = out["methods"][m].get(met)
            if v:
                print(f"  {met} = {v['mean']:.3f} ± {v['std']:.3f}")
        lt = out["methods"][m]["longtail_fmax"]
        if "head" in lt and "tail" in lt:
            print(f"  head Fmax = {lt['head']['mean']:.3f} ± {lt['head']['std']:.3f}   "
                  f"tail Fmax = {lt['tail']['mean']:.3f} ± {lt['tail']['std']:.3f}")
    print(f"[done] -> {args.out}")


if __name__ == "__main__":
    main()
