#!/usr/bin/env python3
"""v10: simulator rebuilt from the official description of the controlled addition.

Official text (starter notebook, Sources): passage components derive from VTUAD v1.3.2;
audio converted to minute-level band energy (minute_band_power); absolute digital gain
discarded; time trajectories, relative acoustic channel and energy varied; combined with
measured SA backgrounds. Thread 36438: numerator = energy of the passage-reference addition,
which may include ambient sound of the original recording; same observed cells, linear units.

Changes vs v3-v9: the full VTUAD v1.3.2 strict-interval vessel pool (509 clips, whole clip
energy incl. ONC ambient), trajectory = crop / time-stretch / reverse / offset, smooth random
channel filter, broad a-priori share prior, a-priori missingness prior (no Test-derived
settings). Model: LightGBM on per-window relative-dB features. Validation: site-held-out
(clips seen) and site x hull-held-out. Test.csv: frozen inference only.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import train_v3_v4 as tv  # noqa: E402

DATA, REPORTS, SUBS = ROOT / "data", ROOT / "reports", ROOT / "submissions"
FOLDS = [["10_Sea_Point", "13_Saldhana_Bay"], ["01_Richards_Bay", "03_Cape_Recife"],
         ["02_Durban", "06_Riy_Banks"], ["04_Bird_Island", "09_Fish_Hoek"],
         ["05_St_Croix_Island", "07_St_Francis"]]
SITE_FOLD = {s: k for k, fs in enumerate(FOLDS) for s in fs}
log = lambda m: print(m, flush=True)


def sa_backgrounds(rng, cap=2500, cap_burst=400):
    cache = REPORTS / "v10_cache" / f"sa_bg_{cap}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True); return z["db"], z["site"]
    wins, sites = [], []
    for f in sorted((DATA / "acoustics").glob("*.parquet")):
        site = f.stem; burst = ("Cape_Recife" in site) or ("Riy_Banks" in site)
        L = 12 if burst else 15
        df = pd.read_parquet(f, columns=["recorder", "t", "dur"] + tv.COMMON).sort_values(["recorder", "t"])
        X = np.array(df[tv.COMMON].to_numpy(np.float64), copy=True); X[X <= -150] = np.nan
        dur = df["dur"].to_numpy(); t = pd.to_datetime(df["t"]).to_numpy(); rec = df["recorder"].to_numpy()
        valid = (dur >= 55) & np.isfinite(X).all(1) & (np.nanmin(X, 1) >= 0)
        n = len(df); dt = np.diff(t).astype("timedelta64[s]").astype(np.int64)
        gap = np.concatenate([((dt < 50) | (dt > 70)) | (rec[1:] != rec[:-1]), [True]])
        cb = np.concatenate([[0], np.cumsum(~valid)]); cg = np.concatenate([[0], np.cumsum(gap)])
        st = np.arange(0, n - L + 1)
        ok = ((cb[st + L] - cb[st]) == 0) & ((cg[st + L - 1] - cg[st]) == 0)
        cand = st[ok]
        k = cap_burst if burst else cap
        pick = np.sort(rng.choice(cand, size=min(k, len(cand)), replace=False))
        for i in pick:
            c = X[i:i + L]
            if burst:
                cv = np.full((15, 25), np.nan); off = int(rng.integers(0, 4)); cv[off:off + 12] = c; c = cv
            wins.append(c); sites.append(site)
        log(f"  bg {site}: cand {len(cand)} -> {len(pick)}")
    db, site = np.stack(wins).astype(np.float32), np.array(sites)
    cache.parent.mkdir(exist_ok=True, parents=True); np.savez_compressed(cache, db=db, site=site)
    return db, site


def load_clips():
    z = np.load(DATA / "vtuad_strict" / "strict_tol_bands.npz")
    idx = pd.read_csv(DATA / "vtuad_strict" / "strict_tol_bands_index.csv")
    clips = [z["energy"][i, :int(n)] for i, n in enumerate(z["n_min"])]
    return clips, idx


def trajectory(V, rng):
    """Vary the time trajectory of a clip (minutes x 25 linear) onto a 15-minute canvas."""
    if rng.random() < 0.5:
        V = V[::-1]
    n = len(V)
    mode = rng.random()
    if mode < 0.4 and n >= 15:                       # plain crop of a long clip
        s = int(rng.integers(0, n - 14)); W = V[s:s + 15].copy()
        return W
    # time-stretch to a random duration, then place (may clip at either edge)
    D = int(np.clip(round(n * np.exp(rng.uniform(np.log(0.5), np.log(3.0)))), 1, 40))
    if rng.random() < 0.3:
        D = int(rng.integers(15, 41))               # covers the whole window
    src = np.linspace(0, n - 1, D)
    LV = np.log(V)
    lo = np.floor(src).astype(int); hi = np.minimum(lo + 1, n - 1); w = (src - lo)[:, None]
    S = np.exp((1 - w) * LV[lo] + w * LV[hi])
    W = np.zeros((15, 25))
    start = int(rng.integers(-D + 1, 15)) if D <= 15 else int(rng.integers(-(D - 15), 1))
    for k in range(D):
        tt = start + k
        if 0 <= tt < 15:
            W[tt] = S[k]
    return W


def channel(rng):
    x = np.linspace(-1, 1, 25)
    c = rng.normal(0, 4.0) * x + rng.normal(0, 2.0) * (x ** 2 - 1 / 3)
    for _ in range(2):
        c += rng.normal(0, 1.5) * np.cos(np.pi * rng.uniform(1, 4) * x + rng.uniform(0, 2 * np.pi))
    c += rng.normal(0, 0.5, 25)
    return 10 ** (c / 10.0)


def mix(bg, V, rng, p_zero):
    bg = bg.astype(np.float64).copy()
    for row in (0, 14):                                # a-priori edge-minute missingness
        if rng.random() < 0.25:
            bg[row] = np.nan
    mask = np.isfinite(bg)
    ebg = np.where(mask, 10 ** (bg / 10), 0.0)
    if V is None or rng.random() < p_zero:
        add = np.zeros_like(ebg)
    else:
        W = trajectory(V, rng) * channel(rng)[None, :]
        if rng.random() < 0.3:                         # smooth extra energy envelope
            tc = rng.uniform(-3, 18); wd = rng.uniform(1.5, 8)
            W *= (0.1 + np.exp(-0.5 * ((np.arange(15) - tc) / wd) ** 2))[:, None]
        ow = W[mask].sum()
        if ow <= 0:
            add = np.zeros_like(ebg)
        else:
            s = rng.uniform(0.005, 0.98) if rng.random() < 0.5 else float(np.clip(rng.beta(1.3, 2.5), 0.005, 0.98))
            g = s / (1 - s) * ebg[mask].sum() / ow
            add = np.where(mask, g * W, 0.0)
    m = ebg + add
    db = np.full((15, 25), np.nan)
    good = mask & (m > 0)
    db[good] = np.round(10 * np.log10(m[good]), 1)
    obs = np.isfinite(db)
    y = float(add[obs].sum() / max(m[obs].sum(), 1e-30)) if add.any() else 0.0
    return db.astype(np.float32), y


def features(db):
    """Vectorised per-window features in relative dB (no Test statistics used)."""
    db = db.astype(np.float64)
    E = 10 ** (db / 10)
    med = np.nanmedian(db.reshape(len(db), -1), axis=1)[:, None, None]
    rel = db - med
    bmed = np.nanmedian(rel, axis=1); bmin = np.nanmin(rel, axis=1); bmax = np.nanmax(rel, axis=1)
    bstd = np.nanstd(rel, axis=1)
    Em = np.nanmean(E, axis=1); bmean = 10 * np.log10(Em) - med[:, 0]
    tot = 10 * np.log10(np.nansum(E, axis=2)) - med[:, :, 0]
    tot[~np.isfinite(db).any(2)] = np.nan
    q20 = np.nanpercentile(rel, 20, axis=1)
    excess = 1 - 10 ** ((q20 - bmean) / 10)          # fraction of band energy above its quiet level
    nmiss = (~np.isfinite(db)).all(2).sum(1)[:, None]
    F = np.hstack([rel.reshape(len(db), -1), bmed, bmin, bmax, bstd, bmean, q20, excess, tot,
                   np.sort(np.nan_to_num(tot, nan=-99), axis=1), med[:, 0], nmiss])
    return F.astype(np.float32)


def check_sub(path):
    s = pd.read_csv(DATA / "sample_submission.csv", dtype={"ID": str}); d = pd.read_csv(path, dtype={"ID": str})
    v = d[["share_added_vessel", "score_added_vessel"]].to_numpy()
    return dict(rows=len(d), ids=bool((d.ID.values == s.ID.values).all()), cols=d.columns.tolist() == s.columns.tolist(),
                finite=bool(np.isfinite(v).all()), in01=bool(((v >= 0) & (v <= 1)).all()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150000)
    ap.add_argument("--seed", type=int, default=1010)
    ap.add_argument("--p_zero", type=float, default=0.5)
    ap.add_argument("--trees", type=int, default=1200)
    ap.add_argument("--tag", default="v10")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    import lightgbm as lgb
    t0 = time.time(); rng = np.random.default_rng(a.seed)
    bg, bsite = sa_backgrounds(np.random.default_rng(7))
    clips, idx = load_clips()
    hulls = idx.hull_id.unique(); hperm = np.random.default_rng(11).permutation(len(hulls))
    hfold = {h: int(i % 5) for i, h in zip(hperm, hulls)}
    cfold = idx.hull_id.map(hfold).to_numpy()
    log(f"bg {len(bg)}  clips {len(clips)}  hulls {len(hulls)}")
    n = a.n
    DB = np.zeros((n, 15, 25), np.float32); y = np.zeros(n); sf = np.zeros(n, int); hf = np.full(n, -1); paired = np.zeros(n, bool)
    for i in range(n):
        j = int(rng.integers(0, len(bg))); sf[i] = SITE_FOLD[bsite[j]]
        if rng.random() < 0.5:   # paired: clip from the same fold as the site (for site x hull CV)
            cands = np.where(cfold == sf[i])[0]; paired[i] = True
        else:
            cands = np.arange(len(clips))
        c = int(rng.choice(cands)); hf[i] = cfold[c]
        DB[i], y[i] = mix(bg[j], clips[c], rng, a.p_zero)
    log(f"mixes done {time.time()-t0:.0f}s  y mean {y.mean():.3f} zero {(y==0).mean():.3f} rmse01 {np.sqrt(np.mean((y-0.1)**2)):.4f}")
    X = features(DB); log(f"features {X.shape} {time.time()-t0:.0f}s")
    params = dict(objective="regression", learning_rate=0.05, num_leaves=127, min_data_in_leaf=40,
                  feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  num_threads=8, verbose=-1, seed=a.seed)
    rmse = lambda p, t: float(np.sqrt(np.mean((np.clip(p, 0, 1) - t) ** 2)))
    res = {"site": [], "site_x_hull": []}
    oof_s = np.full(n, np.nan); oof_sh = np.full(n, np.nan)
    for k in range(a.folds):
        tr = (sf != k) & (hf != k); va_s = sf == k; va_sh = (sf == k) & paired
        m = lgb.train(params, lgb.Dataset(X[tr], y[tr]), num_boost_round=a.trees)
        p = np.clip(m.predict(X[va_s]), 0, 1); oof_s[va_s] = p
        # site x hull: validation rows whose clip hull is in fold k (paired rows) or zero-addition rows
        sel = va_s & ((hf == k) | (y == 0))
        oof_sh[sel] = np.clip(m.predict(X[sel]), 0, 1)
        r1 = rmse(p, y[va_s]); r2 = rmse(oof_sh[sel], y[sel])
        res["site"].append(1 - r1); res["site_x_hull"].append(1 - r2)
        log(f"fold {k}: site-heldout 1-RMSE {1-r1:.4f} (n={va_s.sum()})  site x hull {1-r2:.4f} (n={sel.sum()})  {time.time()-t0:.0f}s")
    ms = np.isfinite(oof_s); mh = np.isfinite(oof_sh)
    out = dict(tag=a.tag, n=n, seed=a.seed, p_zero=a.p_zero, label_mean=float(y.mean()), label_zero=float((y == 0).mean()),
               rmse01=float(np.sqrt(np.mean((y - 0.1) ** 2))),
               site_pooled=1 - rmse(oof_s[ms], y[ms]), site_x_hull_pooled=1 - rmse(oof_sh[mh], y[mh]),
               const01_site=1 - rmse(np.full(ms.sum(), 0.1), y[ms]), folds=res)
    # error by regime
    yy, pp = y[ms], oof_s[ms]
    bins = [(0, 0), (1e-9, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.0)]
    out["err_by_regime"] = [dict(lo=lo, hi=hi, n=int(((yy >= lo) & (yy <= hi)).sum()),
                                 sse_share=float((((pp - yy) ** 2)[(yy >= lo) & (yy <= hi)]).sum() / ((pp - yy) ** 2).sum()),
                                 rmse=rmse(pp[(yy >= lo) & (yy <= hi)], yy[(yy >= lo) & (yy <= hi)])) for lo, hi in bins]
    log(json.dumps({k: v for k, v in out.items() if k != "folds"}, indent=1))
    # final model on everything, frozen Test inference
    m = lgb.train(params, lgb.Dataset(X, y), num_boost_round=a.trees)
    ids, tdb, sample = tv.load_test()
    p = np.clip(m.predict(features(tdb.astype(np.float32))), 0, 1)
    sub = pd.DataFrame({"ID": ids, "share_added_vessel": p, "score_added_vessel": np.clip(p * 2, 0, 1)})
    cdir = REPORTS / "v10_candidates"; cdir.mkdir(exist_ok=True)
    path = cdir / f"sub_{a.tag}.csv"; sub.to_csv(path, index=False)
    v6 = pd.read_csv(SUBS / "sub_v6_recal.csv")["share_added_vessel"].to_numpy()
    out["test"] = dict(check_sub(path), mean=float(p.mean()), zero=float((p < 0.01).mean()),
                       corr_v6=float(np.corrcoef(p, v6)[0, 1]), rmse_vs_v6=float(np.sqrt(np.mean((p - v6) ** 2))))
    out["elapsed_s"] = time.time() - t0
    (REPORTS / f"{a.tag}_metrics.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(REPORTS / "v10_cache" / f"oof_{a.tag}.npz", y=y, oof_s=oof_s, oof_sh=oof_sh, sf=sf, hf=hf)
    m.save_model(str(REPORTS / "v10_cache" / f"model_{a.tag}.txt"))
    log(json.dumps(out["test"], indent=1)); log(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
