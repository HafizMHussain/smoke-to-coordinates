"""Step 4e: train the temporal classifier of YOLO + CNN-LSTM on the cached ResNet50 features (build_features.py).

Model = the repo's FireClassifier head (src/videos/train/train.py): LSTM(2048 -> 256, 1 layer, batch_first), dropout
0.2 on the last output, linear -> 1 logit; BCE loss; Adam (weight decay 1e-4) with cosine annealing to 1e-6, as the
repo. The backbone is frozen, so its features are cached and batches are larger than the repo's 16 (default 64, lr
1e-4 instead of 1e-5). Model selection: the epoch with the lowest validation loss. Writes the per-sample probabilities
of val and test for eval_video.py.
Outputs: <out>/lstm.pt, train_log.csv, scores_val.csv, scores_test.csv
Usage: python -I experiments/video/train_lstm.py --feat experiments/video/features --out experiments/video/lstm_e50
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score


class TemporalHead(nn.Module):
    def __init__(self, d_in=2048, hidden=256, p_drop=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=d_in, hidden_size=hidden, batch_first=True, num_layers=1)
        self.dropout = nn.Dropout(p_drop)
        self.classifier = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.classifier(self.dropout(out[:, -1])).squeeze(-1)


def load(feat_dir, split, dev):
    x = torch.from_numpy(np.load(Path(feat_dir) / f"feat_{split}.npy", mmap_mode="r")[:]).to(dev)
    with open(Path(feat_dir) / f"samples_{split}.csv", encoding="utf-8") as fh:
        y = torch.tensor([int(r["y"]) for r in csv.DictReader(fh)], dtype=torch.float32, device=dev)
    return x, y


def predict(model, x, bs=4096):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(model(x[i:i + bs].float()))
    return torch.cat(out) if out else torch.zeros(0, device=x.device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    xtr, ytr = load(a.feat, "train", dev)
    xva, yva = load(a.feat, "val", dev)
    print(f"train {len(ytr)} samples ({int(ytr.sum())} on smoke), val {len(yva)} ({int(yva.sum())})")
    model = TemporalHead().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-6)
    lossf = nn.BCEWithLogitsLoss()
    best, log, t0 = None, [], time.time()
    g = torch.Generator(device="cpu").manual_seed(a.seed)
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(ytr), generator=g).to(dev)
        tl = 0.0
        for i in range(0, len(perm), a.batch):
            b = perm[i:i + a.batch]
            loss = lossf(model(xtr[b].float()), ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(b)
        sched.step()
        lv = predict(model, xva)
        vl = lossf(lv, yva).item()
        pv, yv = torch.sigmoid(lv).cpu().numpy(), yva.cpu().numpy()
        ap_, auc = average_precision_score(yv, pv), roc_auc_score(yv, pv)
        log.append(dict(epoch=ep, train_loss=tl / len(ytr), val_loss=vl, val_ap=ap_, val_auc=auc))
        print(f"epoch {ep:2d}: train {tl / len(ytr):.4f} val {vl:.4f} AP {ap_:.3f} AUC {auc:.3f} ({time.time() - t0:.0f} s)",
              flush=True)
        if best is None or vl < best[0]:
            best = (vl, ep, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    torch.save(dict(state_dict=best[2], epoch=best[1], args=vars(a)), out / "lstm.pt")
    with open(out / "train_log.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    for split in ("val", "test"):
        x, _ = load(a.feat, split, dev)
        p = torch.sigmoid(predict(model, x)).cpu().numpy()
        with open(out / f"scores_{split}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["i", "p"])
            w.writerows([[i, f"{v:.5f}"] for i, v in enumerate(p)])
    print(f"best epoch {best[1]} (val loss {best[0]:.4f}); scores written to {out}")


if __name__ == "__main__":
    main()
