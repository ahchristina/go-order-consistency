"""Train the protein function classifier.

Usage:
    python -m experiments.train --tag baseline            # BCE only
    python -m experiments.train --tag consistent          # BCE + order-consistency loss

Output: results/checkpoints/{tag}.pt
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

from models.classifier import FunctionClassifier          # noqa: E402
from consistency.consistency_loss import OrderConsistencyLoss  # noqa: E402


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="baseline / consistent")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--consistency-w", type=float, default=None)
    args = ap.parse_args()

    with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    mcfg, dcfg, cc = cfg["model"], cfg["data"], cfg["consistency"]
    out = os.path.join(ROOT, dcfg["processed_dir"])

    Xtr = np.load(os.path.join(out, "emb_train.npy"))
    Ytr = np.load(os.path.join(out, "labels_train.npy"))
    label_list = load_json(os.path.join(out, "label_list.json"))
    dag = load_json(os.path.join(out, "go_dag.json"))

    epochs = args.epochs or mcfg["epochs"]
    use_cons = (args.tag == "consistent")
    w_cons = args.consistency_w if args.consistency_w is not None else cc["consistency_loss_w"]

    # Edges: parent_idx, child_idx (both inside label_list)
    idx = {t: i for i, t in enumerate(label_list)}
    edges = []
    for p, c in dag["edges"]:
        if p in idx and c in idx:
            edges.append((idx[p], idx[c]))

    torch.manual_seed(dcfg.get("seed", 42))
    model = FunctionClassifier(Xtr.shape[1], Ytr.shape[1],
                               mcfg["hidden_dim"], mcfg["dropout"])
    model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=mcfg["lr"],
                            weight_decay=mcfg["weight_decay"])
    bce = torch.nn.BCEWithLogitsLoss()
    cons_loss = OrderConsistencyLoss(edges).cuda() if use_cons else None

    ds = TensorDataset(torch.from_numpy(Xtr).float(),
                       torch.from_numpy(Ytr).float())
    dl = DataLoader(ds, batch_size=mcfg["batch_size"], shuffle=True,
                    num_workers=0, drop_last=False)

    print(f"[train] tag={args.tag} labels={Ytr.shape[1]} edges={len(edges)} "
          f"consistency_w={w_cons if use_cons else 0}")
    for ep in range(1, epochs + 1):
        model.train()
        tot, tot_bce, tot_cons = 0.0, 0.0, 0.0
        for xb, yb in dl:
            xb, yb = xb.cuda(), yb.cuda()
            logits = model(xb)
            loss_bce = bce(logits, yb)
            loss = loss_bce
            if use_cons:
                loss_c = cons_loss(logits)
                loss = loss_bce + w_cons * loss_c
                tot_cons += loss_c.item() * xb.size(0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += xb.size(0)
            tot_bce += loss_bce.item() * xb.size(0)
        line = f"ep={ep:02d} bce={tot_bce/tot:.4f}"
        if use_cons:
            line += f" cons={tot_cons/tot:.4f}"
        print(line)

    os.makedirs(os.path.join(ROOT, "results/checkpoints"), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(ROOT, "results/checkpoints", args.tag + ".pt"))
    print(f"[done] saved results/checkpoints/{args.tag}.pt")


if __name__ == "__main__":
    main()
