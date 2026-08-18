"""train_driftnet.py -- train the two-head net. Runs identically on CPU here
(for a smoke test) and on a Colab/Kaggle T4 (for the real run)."""
import argparse
import json
import time

import numpy as np
import torch

from driftnet import DriftNet, Pairs, evaluate, loss_fn


def main(a):
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tr = np.load(a.train, allow_pickle=True)
    va = np.load(a.val, allow_pickle=True)
    Xtr, Ytr, Xva, Yva = tr["X"], tr["Y"], va["X"], va["Y"]
    if a.limit:
        Xtr, Ytr = Xtr[:a.limit], Ytr[:a.limit]
        Xva, Yva = Xva[:max(8, a.limit // 4)], Yva[:max(8, a.limit // 4)]
    print(f"device={dev}  train={Xtr.shape}  val={Xva.shape}  "
          f"fail-rate train={Ytr[:,2].mean():.3f} val={Yva[:,2].mean():.3f}")

    dl_tr = torch.utils.data.DataLoader(Pairs(Xtr, Ytr, True), batch_size=a.bs,
                                        shuffle=True, num_workers=a.workers,
                                        drop_last=True)
    dl_va = torch.utils.data.DataLoader(Pairs(Xva, Yva, False), batch_size=a.bs,
                                        num_workers=a.workers)

    model = DriftNet(width=a.width).to(dev)
    n = sum(p.numel() for p in model.parameters())
    print(f"params: {n/1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=max(1, a.epochs * len(dl_tr)))
    best, hist = None, []

    for ep in range(a.epochs):
        model.train()
        t0, agg = time.time(), []
        for x, y in dl_tr:
            x, y = x.to(dev), y.to(dev)
            loss, parts = loss_fn(model(x), y, w_amb=a.w_amb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            agg.append(parts)
        m = evaluate(model, dl_va, dev)
        tr_l = {k: float(np.mean([d[k] for d in agg])) for k in agg[0]}
        hist.append(dict(epoch=ep, **m, **{f"tr_{k}": v for k, v in tr_l.items()}))
        print(f"ep {ep:3d}  {time.time()-t0:5.1f}s  "
              f"tr theta {tr_l['theta']:.4f} scale {tr_l['scale']:.4f} amb {tr_l['amb']:.4f}  |  "
              f"VAL dtheta {m['theta_mae']:.4f} (p90 {m['theta_p90']:.4f})  "
              f"dscale {m['scale_mae']:.5f} (p90 {m['scale_p90']:.5f})  "
              f"ambAUC {m['amb_auc']:.3f}")
        score = m["theta_mae"] / 0.05 + m["scale_mae"] / 0.005
        if best is None or score < best[0]:
            best = (score, ep)
            torch.save({"model": model.state_dict(), "width": a.width,
                        "epoch": ep, "val": m}, a.out)
    print(f"\nbest epoch {best[1]} -> {a.out}")
    json.dump(hist, open(a.out.replace(".pt", "_history.json"), "w"), indent=1)

    # Classical baselines on the SAME val pairs, straight from the tensor meta,
    # so the comparison is like-for-like rather than against a remembered number.
    meta = json.loads(str(va["meta"]))[:len(Yva)]
    ct = np.abs([m_["theta_cls"] - Yva[i, 0] for i, m_ in enumerate(meta)])
    cs = np.abs([m_["scale_cls"] - m_["scale_true"] for m_ in meta])
    print(f"CLASSICAL on same val: dtheta {ct.mean():.4f} (p90 {np.percentile(ct,90):.4f})  "
          f"dscale {cs.mean():.5f} (p90 {np.percentile(cs,90):.5f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="/home/claude/ps2/tensors/train.npz")
    ap.add_argument("--val", default="/home/claude/ps2/tensors/val.npz")
    ap.add_argument("--out", default="/home/claude/ps2/driftnet.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--w-amb", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    main(ap.parse_args())
