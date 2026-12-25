"""Multi-seed training (for redundancy-reduced splits): same logic as
experiments/train.py, with extra --seed and --data-dir arguments to run
mean +/- std on the rr30 split.

Usage:
    python experiments/train_ms.py --tag rr30_seed42 --seed 42 --data-dir data/processed_rr30
    python experiments/train_ms.py --tag rr30_lam05_seed42 --seed 42 \
        --data-dir data/processed_rr30 --use-cons --consistency-w 0.5
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.classifier import FunctionClassifier               # noqa: E402
from consistency.consistency_loss import OrderConsistencyLoss  # noqa: E402


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-dir", default="data/processed_rr30")
    ap.add_argument("--use-cons", action="store_true")
    ap.add_argument("--consistency-w", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        mcfg = yaml.safe_load(f)["model"]
    out_dir = os.path.join(ROOT, args.data_dir) \
        if not os.path.isabs(args.data_dir) else args.data_dir

    Xtr = np.load(os.path.join(out_dir, "emb_train.npy"))
    Ytr = np.load(os.path.join(out_dir, "labels_train.npy"))
    label_list = load_json(os.path.join(out_dir, "label_list.json"))
    dag = load_json(os.path.join(out_dir, "go_dag.json"))

    idx = {t: i for i, t in enumerate(label_list)}
    edges = [(idx[p], idx[c]) for p, c in dag["edges"] if p in idx and c in idx]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = FunctionClassifier(Xtr.shape[1], Ytr.shape[1],
                               mcfg["hidden_dim"], mcfg["dropout"])
    model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=mcfg["lr"],
                            weight_decay=mcfg["weight_decay"])
    bce = torch.nn.BCEWithLogitsLoss()
    cons_loss = OrderConsistencyLoss(edges).cuda() if args.use_cons else None

    epochs = args.epochs or mcfg["epochs"]
    ds = TensorDataset(torch.from_numpy(Xtr).float(),
                       torch.from_numpy(Ytr).float())
    gen = torch.Generator().manual_seed(args.seed)
    dl = DataLoader(ds, batch_size=mcfg["batch_size"], shuffle=True,
                    num_workers=0, drop_last=False, generator=gen)

    print(f"[train] tag={args.tag} seed={args.seed} labels={Ytr.shape[1]} "
          f"cons_w={args.consistency_w if args.use_cons else 0}")
    for ep in range(1, epochs + 1):
        model.train()
        tot, tot_bce = 0.0, 0.0
        for xb, yb in dl:
            xb, yb = xb.cuda(), yb.cuda()
            logits = model(xb)
            loss = bce(logits, yb)
            if args.use_cons:
                loss = loss + args.consistency_w * cons_loss(logits)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += xb.size(0)
            tot_bce += float(bce(logits.detach(), yb)) * xb.size(0)
        if ep % 10 == 0 or ep == 1:
            print(f"ep={ep:02d} bce={tot_bce/tot:.4f}")

    os.makedirs(os.path.join(ROOT, "results/checkpoints"), exist_ok=True)
    torch.save(model.state_dict(),
               os.path.join(ROOT, "results/checkpoints", args.tag + ".pt"))
    print(f"[done] saved results/checkpoints/{args.tag}.pt")


if __name__ == "__main__":
    main()
