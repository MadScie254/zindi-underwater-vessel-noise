#!/usr/bin/env python3
"""Pessimistic validation (v11). Site-held-out (5 folds) x several simulators, incl. a stress
simulator with station-like background shift and different priors. Uses own mixtures only;
Test.csv is never read here."""
import sys, json, time, argparse
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import train_v10 as t10, train_v3_v4 as tv  # noqa
OUT = ROOT / "reports" / "pessim"; OUT.mkdir(parents=True, exist_ok=True)
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)

def place_old(V, rng):
    """v3-v6 placement (crop/shift or place short clip) without the test-derived bits."""
    vlen = V.shape[0]
    if vlen >= 15:
        s0 = int(rng.integers(0, vlen - 14)) if vlen > 15 else 0
        Vw = V[s0:s0 + 15].copy()
        if rng.random() < 0.35:
            sh = int(rng.integers(-4, 5)); tmp = np.zeros((15, 25)); a, d = max(0, -sh), max(0, sh); k = 15 - abs(sh)
            tmp[d:d + k] = Vw[a:a + k]; Vw = tmp
        return Vw
    Vw = np.zeros((15, 25)); st = int(rng.integers(-vlen + 1, 15))
    for k in range(vlen):
        if 0 <= st + k < 15: Vw[st + k] = V[k]
    return Vw

def tilt_chan(rng):
    return 10 ** ((rng.normal(0, 3.0) / 10) * np.linspace(-1, 1, 25))

def gmix(bg, V, rng, p_zero, edge, share, traj, chan, bgshift=False, nat=None):
    bg = bg.astype(np.float64).copy()
    if nat is not None:   # uncontrolled (natural) vessels already in the background: denominator only
        npool, natp, natlo, nathi, npass = nat
        for _ in range(int(rng.integers(1, npass + 1))):
            if rng.random() >= natp: continue
            Vn = t10.trajectory(npool[int(rng.integers(len(npool)))], rng) * t10.channel(rng)[None, :]
            okb = np.isfinite(bg); eb = np.where(okb, 10 ** (bg / 10), 0.0); sn = rng.uniform(natlo, nathi)
            if Vn[okb].sum() > 0:
                eb = eb + sn / (1 - sn) * eb[okb].sum() / Vn[okb].sum() * Vn
                bg = np.where(okb, 10 * np.log10(np.maximum(eb, 1e-30)), np.nan)
    if bgshift == "aug" and rng.random() < 0.5:   # training-only station augmentation (tilt + per-band offsets; no curvature/drift)
        x = np.linspace(-1, 1, 25); bg = bg + rng.normal(0, 3) * x + rng.normal(0, 1.5, 25)[None, :]
    if bgshift is True:   # station-like shift of the background: spectral tilt/curvature, per-band offsets, slow drift
        x = np.linspace(-1, 1, 25)
        bg = bg + rng.normal(0, 3) * x + rng.normal(0, 2) * (x ** 2 - 1 / 3) + rng.normal(0, 1.0, 25)[None, :] \
             + (rng.normal(0, 1.5) * np.linspace(-1, 1, 15))[:, None]
    if edge[0] > 0 and rng.random() < edge[0] and np.isfinite(bg[0]).all(): bg[0] = np.nan
    if edge[1] > 0 and rng.random() < edge[1] and np.isfinite(bg[14]).all(): bg[14] = np.nan
    mask = np.isfinite(bg); ebg = np.where(mask, 10 ** (bg / 10), 0.0)
    add = np.zeros_like(ebg)
    if rng.random() >= p_zero:
        W = (t10.trajectory(V, rng) if traj == "v10" else place_old(V, rng)) * (t10.channel(rng) if chan == "v10" else tilt_chan(rng))[None, :]
        ow = W[mask].sum()
        if ow > 0:
            s = share(rng); add = np.where(mask, s / (1 - s) * ebg[mask].sum() / ow * W, 0.0)
    m = ebg + add; db = np.full((15, 25), np.nan); good = mask & (m > 0)
    db[good] = np.round(10 * np.log10(m[good]), 1); obs = np.isfinite(db)
    y = float(add[obs].sum() / max(m[obs].sum(), 1e-30)) if add.any() else 0.0
    return db.astype(np.float32), y

old_share = lambda r: float(np.clip(r.beta(1.6, 2.8), 0.03, 0.90))
v10_share = lambda r: r.uniform(0.005, 0.98) if r.random() < 0.5 else float(np.clip(r.beta(1.3, 2.5), 0.005, 0.98))
stress_share = lambda r: float(np.clip(r.beta(0.9, 3.0), 0.005, 0.98))
mixed_share = lambda r: v10_share(r) if r.random() < 0.5 else stress_share(r)

def pools():
    rng = np.random.default_rng(5)
    old = [e for e, _ in tv.load_vtuad_clips()] + [e for e, _ in tv.physics_families(rng, n=12)]
    new, _ = t10.load_clips()
    return old, new

SIMS = {  # name: (pool, p_zero, edge, share, traj, chan, bgshift)
    "OLD_T": ("old", 0.62, (0.42, 0.067), old_share, "old", "tilt", False),   # v3-v9 mixer (test-derived priors)
    "OLD_A": ("old", 0.50, (0.25, 0.25), old_share, "old", "tilt", False),    # same, a-priori priors
    "V10":   ("new", 0.50, (0.25, 0.25), v10_share, "v10", "v10", False),    # v10 simulator
    "STRESS": ("both", 0.60, (0.10, 0.10), stress_share, "v10", "v10", True), # shifted stations + other priors
    "BTRAIN": ("both", 0.50, (0.25, 0.25), old_share, "old", "tilt", False),  # training: OLD_A + natural vessels (old pool) in 40% of bgs
    "BUSY": ("both", 0.55, (0.25, 0.25), old_share, "v10", "v10", False),     # natural vessels in 50% of backgrounds
    "BUSY2": ("both", 0.50, (0.15, 0.30), mixed_share, "v10", "v10", True),   # harder: 1-2 natural vessels (old pool), p .7, + station shift, other prior
    "BTRAIN2": ("both", 0.50, (0.25, 0.25), old_share, "old", "tilt", False), # training: natural vessels from the strict pool, 1-2 passages
    "BTRAIN3": ("both", 0.55, (0.25, 0.25), stress_share, "v10", "v10", False), # training: as BTRAIN2, low-share prior, v10 trajectories
}
SIMS["BTRAIN4"] = ("both", 0.55, (0.25, 0.25), lambda r: float(np.clip(r.beta(0.7, 3.5), 0.005, 0.98)), "v10", "v10", False)
SIMS["BTRAIN3S2"] = SIMS["BTRAIN3"]
SIMS["BTRAIN5"] = SIMS["BTRAIN3"][:6] + ("aug",)
for _b in ["OLD_A", "BTRAIN", "BTRAIN5"]: SIMS[_b + "S2"] = SIMS[_b]
NAT = {"BTRAIN5": ("new", 0.5, 0.02, 0.9, 2), "BTRAIN5S2": ("new", 0.5, 0.02, 0.9, 2), "BTRAINS2": ("old", 0.4, 0.05, 0.7, 1), "BTRAIN4": ("new", 0.6, 0.02, 0.95, 2), "BTRAIN3S2": ("new", 0.5, 0.02, 0.9, 2),
       "BUSY": ("new", 0.5, 0.1, 0.8, 1), "BTRAIN": ("old", 0.4, 0.05, 0.7, 1), "BUSY2": ("old", 0.7, 0.05, 0.95, 2),
       "BTRAIN2": ("new", 0.5, 0.02, 0.9, 2), "BTRAIN3": ("new", 0.5, 0.02, 0.9, 2)}

def gen(name, n, seed, bg, bsite, allowed=None):
    pool_name, pz, edge, share, traj, chan, shift = SIMS[name]
    old, new = pools(); P = {"old": old, "new": new, "both": old + new}[pool_name]
    rng = np.random.default_rng(seed); idx = np.arange(len(bg)) if allowed is None else np.where(allowed)[0]
    D = np.zeros((n, 15, 25), np.float32); y = np.zeros(n, np.float32); sf = np.zeros(n, np.int8)
    for i in range(n):
        j = int(rng.choice(idx)); D[i], y[i] = gmix(bg[j], P[int(rng.integers(len(P)))], rng, pz, edge, share, traj, chan, shift,
                                                 nat=(((new if NAT[name][0] == "new" else old),) + NAT[name][1:] if name in NAT else None))
        sf[i] = t10.SITE_FOLD[bsite[j]]
    return D, y, sf

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n_eval", type=int, default=10000); ap.add_argument("--n_train", type=int, default=30000); ap.add_argument("--only", default="")
    a = ap.parse_args()
    bg, bsite = t10.sa_backgrounds(np.random.default_rng(7))
    for i, nm in enumerate(SIMS):
        if a.only and nm != a.only: continue
        D, y, sf = gen(nm, a.n_eval, 900 + i, bg, bsite); np.savez_compressed(OUT / f"eval_{nm}.npz", D=D, y=y, sf=sf)
        log(f"eval {nm}: y mean {y.mean():.3f} zero {(y==0).mean():.3f} rmse01 {np.sqrt(np.mean((y-0.1)**2)):.3f}")
        D, y, sf = gen(nm, a.n_train, 100 + i + (5000 if nm.endswith("S2") else 0), bg, bsite); np.savez_compressed(OUT / f"train_{nm}.npz", D=D, y=y, sf=sf)
        log(f"train {nm} done")
