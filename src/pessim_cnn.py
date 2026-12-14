#!/usr/bin/env python3
"""CNN per site fold on a training simulator; predict held-out-site eval sets. --fold -1: train all, write test preds.
variant v10: replica of submitted v10 CNN (V10 sim, level scalar). variant robust: OLD_A+V10 sims, no absolute
level input (zeroed), background-shift augmentation (tilt+per-band only, p 0.5)."""
import sys, time, json, argparse, numpy as np, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import train_v10 as t10, train_v3_v4 as tv, pessim as ps  # noqa
from train_v10_cnn import Net, to_tensor
import pandas as pd
OUT = ROOT / "reports" / "pessim"; log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int); ap.add_argument("--variant", default="v10")
ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--per_epoch", type=int, default=24000); ap.add_argument("--threads", type=int, default=3)
a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.fold + 10)
bg, bsite = t10.sa_backgrounds(np.random.default_rng(7)); sf = np.array([t10.SITE_FOLD[s] for s in bsite])
old, new = ps.pools(); rng = np.random.default_rng(300 + a.fold)
ok = np.where(sf != a.fold)[0] if a.fold >= 0 else np.arange(len(bg))

def aug_shift(b, r):
    x = np.linspace(-1, 1, 25); return b + r.normal(0, 3) * x + r.normal(0, 1.5, 25)[None, :]

def batch(n):
    D = np.zeros((n, 15, 25), np.float32); y = np.zeros(n, np.float32)
    for i in range(n):
        b = bg[int(rng.choice(ok))]
        if a.variant == "v10":
            D[i], y[i] = t10.mix(b, new[int(rng.integers(len(new)))], rng, 0.5)
        elif a.variant == "busy":
            nm = "BTRAIN2" if rng.random() < 0.5 else "BTRAIN3"; pn, pz, edge, sh, tr, ch, _ = ps.SIMS[nm]
            P = {"old": old, "new": new, "both": old + new}[pn]; nc = ps.NAT[nm]
            if rng.random() < 0.3: b = aug_shift(b, rng)
            D[i], y[i] = ps.gmix(b, P[int(rng.integers(len(P)))], rng, pz, edge, sh, tr, ch, False,
                                 nat=((new if nc[0] == "new" else old),) + nc[1:])
        else:
            if rng.random() < 0.5: b = aug_shift(b, rng)
            nm = "OLD_A" if rng.random() < 0.5 else "V10"; pn, pz, edge, sh, tr, ch, _ = ps.SIMS[nm]
            P = old if pn == "old" else new
            D[i], y[i] = ps.gmix(b, P[int(rng.integers(len(P)))], rng, pz, edge, sh, tr, ch, False)
    return D, y

def tens(D):
    X, L = to_tensor(D)
    if a.variant != "v10": L = torch.zeros_like(L)
    return X, L

net = Net(); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
steps = a.epochs * (a.per_epoch // 512); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
t0 = time.time()
for ep in range(a.epochs):
    D, y = batch(a.per_epoch); X, L = tens(D); Y = torch.from_numpy(y); perm = torch.randperm(len(Y)); tot = 0
    for i in range(0, len(Y) - 511, 512):
        b = perm[i:i + 512]; loss = ((net(X[b], L[b]) - Y[b]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item()
    log(f"fold {a.fold} {a.variant} ep {ep} train_rmse {np.sqrt(tot / (len(Y) // 512)):.4f} {time.time()-t0:.0f}s")
net.eval()
def pred(D):
    X, L = tens(D)
    with torch.no_grad(): return np.concatenate([net(X[i:i+4096], L[i:i+4096]).numpy() for i in range(0, len(D), 4096)])
if a.fold >= 0:
    res = {}
    for nm in ["OLD_T", "OLD_A", "V10", "STRESS", "BUSY", "BUSY2"]:
        z = np.load(OUT / f"eval_{nm}.npz"); va = z["sf"] == a.fold
        res[nm] = pred(z["D"][va]); log(f"fold {a.fold} on {nm}: {1-np.sqrt(np.mean((res[nm]-z['y'][va])**2)):.4f}")
    np.savez_compressed(OUT / f"pred_cnn_{a.variant}_f{a.fold}.npz", **res)
else:
    ids, tdb, _ = tv.load_test(); p = np.clip(pred(tdb.astype(np.float32)), 0, 1)
    np.save(OUT / f"test_cnn_{a.variant}.npy", p); torch.save(net.state_dict(), OUT / f"cnn_{a.variant}.pt"); log(f"test mean {p.mean():.3f}")
