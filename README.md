# Order Consistency Constraints for Protein Function Prediction on the Gene Ontology

Code accompanying the study of order-consistency constraints in automatic protein
function prediction (AFP).

## Idea

The Gene Ontology (GO) is a directed acyclic graph (DAG) under the
`is-a` / `part-of` partial order: if a protein is annotated with a term, it must
also be annotated with every ancestor of that term. A valid predicted label set
must therefore be an **order ideal** (downward closed): for every predicted term,
all its ancestors are included.

This project compares:

- **Training-time soft constraint**: a monotonicity loss penalizing
  `score(parent) < score(child)`.
- **Prediction-time projections**:
  - ancestor closure (set completion),
  - max-propagation (true-path score elevation),
  - poset isotonic regression (`L2`-optimal monotone projection).

## Repository layout

```
consistency/
  go_dag.py              # GO DAG: ancestor/descendant closure, order-ideal checks
  isotonic_poset.py      # Poset isotonic projection and order-ideal projection
  consistency_loss.py    # Training-time order-consistency soft hinge loss
models/
  classifier.py          # MLP classifier on ESM-2 embeddings
eval/
  metrics.py             # Fmax, AUPR, Smin, OVR/ACR, non-ideal fraction
experiments/
  train.py               # Train baseline / consistency model
  train_ms.py            # Multi-seed training on a redundancy-reduced split
  evaluate.py            # Method-aware evaluation with none/closure/iso post-processing
  supplement_eval.py      # Evaluation adding max-propagation and projected-score metrics
  rebuttal_eval.py       # Vectorized evaluation (Fmax/AUPR/Smin/OVR, long tail)
  homology_baseline.py   # Homology best-hit transfer baseline via MMseqs2
  homology_py.py         # Pure-Python alternative homology baseline
  aggregate_seeds.py     # Aggregate multi-seed results into mean +/- std
```

## Data

Reviewed human proteins (taxid 9606) from UniProtKB/Swiss-Prot, GO annotations
from GOA, and the ontology from the Gene Ontology. Experimentally supported
evidence codes are retained.

The processed artifacts are expected under the configured data directory:
`emb_train.npy`, `emb_test.npy`, `labels_train.npy`, `labels_test.npy`,
`label_list.json`, `go_dag.json`, `ic.json`, `protein_labels.json`, `split.json`.
Checkpoints and processed data are not included in this repository.

## Dependencies

```bash
pip install -r requirements.txt
```

## Usage

Training:

```bash
python -m experiments.train --tag baseline            # BCE only
python -m experiments.train --tag consistent            # BCE + consistency loss
```

Evaluation:

```bash
python experiments/evaluate.py --tag baseline --post none
python experiments/evaluate.py --tag baseline --post closure
python experiments/evaluate.py --tag baseline --post iso
python experiments/supplement_eval.py --tag baseline
python experiments/rebuttal_eval.py --tag baseline --methods none,closure,maxprop,iso
```

Multi-seed aggregation:

```bash
python experiments/aggregate_seeds.py results/rr30/rebuttal_rr30_seed*.json \
    --out results/rr30/aggregate_baseline.json
```

## Notes

- Fmax / AUPR / Smin follow the CAFA evaluation protocol; OVR measures the
  fraction of predicted positives whose ancestors are not fully included.
- Projection methods operate on scores after the base model produces them; they do
  not retrain the classifier.
