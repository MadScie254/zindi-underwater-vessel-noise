#!/usr/bin/env python3
"""v10 CNN: same simulator as train_v10.py (official-description VTUAD v1.3.2 additions),
fresh mixtures every epoch. --holdout k trains without fold-k sites and fold-k hulls and
reports site-held-out and site x hull-held-out 1-RMSE on fixed validation mixtures.
--holdout -1 trains on everything and writes frozen Test predictions."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import train_v10 as t10, train_v3_v4 as tv  # noqa: E402
log = lambda m: print(m, flush=True)


def to_tensor(db):
    db = db.astype(np.float32)
    mask = np.isfinite(db)
    med = np.nanmedian(db.reshape(len(db), -1), axis=1)[:, None, None]
    rel = np.where(mask, db - med, 0.0)
    bmed = np.nanmedian(np.where(mask, db - med, np.nan), axis=1, keepdims=True)
    bmed = np.nan_to_num(bmed)
    brel = np.where(mask, rel - bmed, 0.0)
    x = np.stack([rel / 10, brel / 10, mask.astype(np.float32)], 1)
    return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(((med[:, 0, 0] - 70) / 15).astype(np.float32))[:, None]


class Block(nn.Module):
    def __init__(s, c):
        super().__init__(); s.f = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.GELU(),
                                               nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c))
    def forward(s, x): return torch.nn.functional.gelu(x + s.f(x))


class Net(nn.Module):
    def __init__(s, c=64):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv2d(3, c, 3, padding=1), nn.BatchNorm2d(c), nn.GELU())
        s.blocks = nn.Sequential(*[Block(c) for _ in range(4)])
        s.band = nn.Sequential(nn.Conv2d(c, 16, 1), nn.GELU())
        s.head = nn.Sequential(nn.Linear(16 * 25 + 2 * c + 1, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))
    def forward(s, x, lvl):
        h = s.blocks(s.stem(x))                      # (B,c,15,25)
        b = s.band(h).mean(2).flatten(1)            # per-band summary over time
        g = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
        return torch.sigmoid(s.head(torch.cat([b, g, lvl], 1)))[:, 0]


def gen(n, bg, bsite_fold, clips, clip_ok, bg_ok, rng, p_zero):
    bi = np.where(bg_ok)[0]; ci = np.where(clip_ok)[0]
    D = np.zeros((n, 15, 25), np.float32); y = np.zeros(n, np.float32)
    for i in range(n):
        D[i], y[i] = t10.mix(bg[rng.choice(bi)], clips[rng.choice(ci)], rng, p_zero)
    return D, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--per_epoch", type=int, default=80000)
    ap.add_argument("--seed", type=int, default=2101)
    ap.add_argument("--p_zero", type=float, default=0.5)
    ap.add_argument("--tag", default="v10cnn")
    a = ap.parse_args()
    torch.manual_seed(a.seed); torch.set_num_threads(int(__import__("os").environ.get("NT","8"))); rng = np.random.default_rng(a.seed)
    t0 = time.time()
    bg, bsite = t10.sa_backgrounds(np.random.default_rng(7))
    clips, idx = t10.load_clips()
    hulls = idx.hull_id.unique(); hperm = np.random.default_rng(11).permutation(len(hulls))
    hfold = {h: int(i % 5) for i, h in zip(hperm, hulls)}; cf = idx.hull_id.map(hfold).to_numpy()
    sfold = np.array([t10.SITE_FOLD[s] for s in bsite])
    k = a.holdout
    tr_bg = sfold != k if k >= 0 else np.ones(len(bg), bool)
    tr_cl = cf != k if k >= 0 else np.ones(len(clips), bool)
    if k == -2:   # period hold-out: last 30% (time order) of every site's windows; hull fold 0 held out
        late = np.zeros(len(bg), bool)
        for s in np.unique(bsite):
            ii = np.where(bsite == s)[0]; late[ii[int(0.7 * len(ii)):]] = True
        tr_bg = ~late; tr_cl = cf != 0; vmask = late; vcl = cf == 0
    elif k >= 0:
        vmask = sfold == k; vcl = cf == k
    if k >= 0 or k == -2:
        vr = np.random.default_rng(99)
        Vs, ys = gen(8000, bg, sfold, clips, np.ones(len(clips), bool), vmask, vr, a.p_zero)     # held-out bg, clips seen
        Vh, yh = gen(8000, bg, sfold, clips, vcl, vmask, vr, a.p_zero)                           # held-out bg x hull
        Xs = to_tensor(Vs); Xh = to_tensor(Vh)
    net = Net(); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = a.epochs * (a.per_epoch // 512); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    def evaluate(X, y):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(y), 4096): out.append(net(X[0][i:i+4096], X[1][i:i+4096]).numpy())
        net.train(); p = np.concatenate(out); return 1 - float(np.sqrt(np.mean((p - y) ** 2))), p
    hist = []
    for ep in range(a.epochs):
        D, y = gen(a.per_epoch, bg, sfold, clips, tr_cl, tr_bg, rng, a.p_zero)
        X, L = to_tensor(D); Y = torch.from_numpy(y)
        perm = torch.randperm(len(Y)); tot = 0
        for i in range(0, len(Y) - 511, 512):
            b = perm[i:i+512]
            loss = ((net(X[b], L[b]) - Y[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        msg = f"ep {ep} train_rmse {np.sqrt(tot/(len(Y)//512)):.4f} {time.time()-t0:.0f}s"
        if (k >= 0 or k == -2) and (ep % 3 == 2 or ep == a.epochs - 1):
            s1, _ = evaluate(Xs, ys); s2, _ = evaluate(Xh, yh); msg += f"  val site {s1:.4f}  site x hull {s2:.4f}"
            hist.append(dict(ep=ep, site=s1, site_x_hull=s2))
        log(msg)
    out = dict(tag=a.tag, holdout=k, epochs=a.epochs, per_epoch=a.per_epoch, hist=hist)
    if k >= 0 or k == -2:
        s1, ps = evaluate(Xs, ys); s2, ph = evaluate(Xh, yh)
        out.update(site=s1, site_x_hull=s2, const01_site=1 - float(np.sqrt(np.mean((ys - 0.1) ** 2))))
        np.savez_compressed(ROOT / "reports" / "v10_cache" / f"val_{a.tag}.npz", ys=ys, ps=ps, yh=yh, ph=ph)
    else:
        ids, tdb, sample = tv.load_test()
        Xt = to_tensor(tdb.astype(np.float32)); net.eval()
        with torch.no_grad(): p = net(*Xt).numpy()
        sub = pd.DataFrame({"ID": ids, "share_added_vessel": np.clip(p, 0, 1), "score_added_vessel": np.clip(2 * p, 0, 1)})
        path = ROOT / "reports" / "v10_candidates" / f"sub_{a.tag}.csv"; path.parent.mkdir(exist_ok=True); sub.to_csv(path, index=False)
        torch.save(net.state_dict(), ROOT / "reports" / "v10_cache" / f"{a.tag}.pt")
        out["test_mean"] = float(p.mean())
    (ROOT / "reports" / f"{a.tag}_metrics.json").write_text(json.dumps(out, indent=1))
    log(json.dumps(out)[:600])


if __name__ == "__main__":
    main()
