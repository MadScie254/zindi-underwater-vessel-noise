#!/usr/bin/env python3
"""v7: realistic-passage mixer (mixer_v7.py) + extended per-window features
(features_v7.py) + GBM ensemble; v8 hedge = same model trained on the union of
old (v3-v6) and new mixes.

Compliance: released SA backgrounds + declared VTUAD v1.3.2 clips (13-clip
subset; with --ext also a seeded random subset of other VTUAD v1.3.2 classes
from the same DOI) + declared physics-family methods (see mixer_v7 docstring).
No clip-matching; every feature is computed per window independently;
Test.csv is used only for frozen inference + format checks at the very end.
Public leaderboard scores are not used anywhere.
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import unmix  # noqa: E402
import train_v3_v4 as tv  # noqa: E402
import train_v5_v6 as t56  # noqa: E402
import mixer_v7 as mx  # noqa: E402
import features_v7 as fx  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SUBS, REPORTS, DATA = ROOT / "submissions", ROOT / "reports", ROOT / "data"
SEED = 2027
log = tv.log
rmse = t56.rmse
SITE_FOLD = {"10_Sea_Point": 0, "13_Saldhana_Bay": 0, "01_Richards_Bay": 1, "03_Cape_Recife": 1,
             "02_Durban": 2, "06_Riy_Banks": 2, "04_Bird_Island": 3, "09_Fish_Hoek": 3,
             "05_St_Croix_Island": 4, "07_St_Francis": 4}
V6_GRID_W1 = [(1.0, c, k, t) for c in (0.0, 0.05, 0.1, 0.15) for k in np.round(np.arange(0.5, 1.21, 0.05), 2)
              for t in (0.0, 0.02, 0.05, 0.1)]


def load_ext():
    p = DATA / "vtuad" / "tol_bands_ext.npz"
    z = np.load(p, allow_pickle=True)
    out = []
    for i in range(len(z["n_min"])):
        e = z["energy"][i, :int(z["n_min"][i])]
        if np.isfinite(e).all() and (e > 0).all():
            out.append((e, str(z["labels"][i])))
    return out


def build(sa, sites, pool, src_fold_of, n, rng, mode):
    """mode 'old' -> tv.mix_one (v3-v6 mixer); 'new' -> mixer_v7."""
    db = np.zeros((n, 15, 25)); y = np.zeros(n); f = np.zeros(n, int)
    g = np.empty(n, dtype=object); src = np.zeros(n, int)
    by_fold = {}
    for s, k in src_fold_of.items():
        by_fold.setdefault(k, []).append(s)
    for i in range(n):
        j = int(rng.integers(0, len(sa))); s = int(rng.integers(0, len(pool)))
        if mode == "old":
            db[i], y[i], f[i] = tv.mix_one(sa[j], pool[s]["E_old"], rng, p_zero=0.62)
        else:
            srcs = [pool[s]["src"]]
            if rng.random() < 0.12:
                s2 = int(rng.choice(by_fold[src_fold_of[s]]))
                srcs.append(pool[s2]["src"])
            db[i], y[i], f[i] = mx.mix_one_v7(sa[j], srcs, rng, p_zero=0.62)
        g[i] = sites[j]; src[i] = s
    return db, y, f, g, src


def feats(db):
    X, r1 = unmix.extract_many(db, log_every=10000)
    X = tv.winsorize(X)
    Xe = fx.extra_many(db)
    return X, np.hstack([X, Xe]), r1


def fold_masks(scheme, k, site_fold, src_fold):
    if scheme == "site":
        va = site_fold == k
        return ~va, va
    va = (site_fold == k) & (src_fold == k)
    tr = (site_fold != k) & (src_fold != k)
    return tr, va


def fit_pred(Xtr, ytr, ftr, Xvas):
    clf, models = t56.fit_all(Xtr, ytr, ftr)
    return [t56.predict_all(clf, models, Xv) for Xv in Xvas]


def rules_old(p, r1, e):
    return {"v3": np.clip(np.where(p >= 0.75, 0.7 * p * r1, 0), 0, 1),
            "v4": np.clip(np.where(e >= 0.10, e, 0), 0, 1),
            "v5": np.clip(0.85 * e, 0, 1),
            "v6": np.clip(np.where(e >= 0.05, 0.15 + 0.75 * (e - 0.15), 0), 0, 1)}


def v6fam(e, prm):
    return t56.v6_pred((np.zeros_like(e), np.zeros_like(e), e), *prm)


def tune_v6(e, y):
    prm, _, _ = t56.tune((np.zeros_like(e), np.zeros_like(e), e), y, t56.v6_pred, V6_GRID_W1)
    return prm


def summ(y, pr, fold):
    fr = [1 - rmse(pr[fold == k], y[fold == k]) for k in range(5)]
    return dict(pooled=1 - rmse(pr, y), worst=min(fr), folds=[round(v, 4) for v in fr],
                mean=float(pr.mean()), zero=float((pr == 0).mean()), y_mean=float(y.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", action="store_true")
    ap.add_argument("--n", type=int, default=24000)
    ap.add_argument("--tag", default="v7")
    ap.add_argument("--seed", type=int, default=2027)
    a = ap.parse_args()
    global SEED
    SEED = a.seed
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    sa, sites = tv.load_sa_windows()
    clips = tv.load_vtuad_clips()
    if a.ext:
        ext = load_ext(); log(f"extended VTUAD clips: {len(ext)}")
        clips = clips + ext
    old_phys = tv.physics_families(np.random.default_rng(SEED + 10), n=12)
    new_phys = mx.physics_bank(np.random.default_rng(SEED + 11), 24)
    # shared pool: VTUAD clips (used by both mixers) + physics sources
    pool = []
    for E, lab in clips:
        pool.append(dict(kind="clip", label=lab, E_old=E, src=("clip", E)))
    n_clip = len(pool)
    for i in range(24):
        S, lab = new_phys[i]
        Eo, labo = old_phys[i % 12]
        pool.append(dict(kind="phys", label=lab + "|" + labo, E_old=Eo, src=("phys", S)))
    perm = np.random.default_rng(SEED + 1).permutation(len(pool))
    src_fold_of = {int(s): i % 5 for i, s in enumerate(perm)}
    log(f"pool: {n_clip} VTUAD clips + 24 physics = {len(pool)} sources; labels "
        f"{sorted(set(p['label'].split('|')[0] for p in pool[:n_clip]))}")

    D = {}
    for mode, seed_off in (("old", 100), ("new", 200)):
        db, y, f, g, src = build(sa, sites, pool, src_fold_of, a.n, np.random.default_rng(SEED + seed_off), mode)
        X22, Xall, r1 = feats(db)
        site_fold = np.array([SITE_FOLD[s] for s in g])
        sf = np.array([src_fold_of[int(s)] for s in src])
        zr = np.random.default_rng(SEED + seed_off + 2).integers(0, 5, a.n)
        sf = np.where(f == 1, sf, zr)
        D[mode] = dict(y=y, f=f, g=g, src=src, X22=X22, X=Xall, r1=r1, site_fold=site_fold, src_fold=sf)
        log(f"[{mode}] mixes={a.n} y mean={y.mean():.3f} zero={(y==0).mean():.3f} "
            f"RMSE(y,0.1)={rmse(y,0.1):.4f} p90={np.percentile(y,90):.3f}  t={time.time()-t0:.0f}s")

    # model specs: name -> (train sets, feature key)
    specs = {"OLD": (["old"], "X22"), "NEW22": (["new"], "X22"), "V7": (["new"], "X"), "V8U": (["old", "new"], "X")}
    results, oof = {}, {}
    for scheme in ("site_x_vessel", "site"):
        P = {(m, ev): {"p": np.full(a.n, np.nan), "e": np.full(a.n, np.nan), "fold": np.full(a.n, -1)}
             for m in specs for ev in ("old", "new")}
        for k in range(5):
            masks = {md: fold_masks(scheme, k, D[md]["site_fold"], D[md]["src_fold"]) for md in D}
            for m, (trs, fk) in specs.items():
                Xtr = np.vstack([D[md][fk][masks[md][0]] for md in trs])
                ytr = np.concatenate([D[md]["y"][masks[md][0]] for md in trs])
                ftr = np.concatenate([D[md]["f"][masks[md][0]] for md in trs])
                outs = fit_pred(Xtr, ytr, ftr, [D[ev][fk][masks[ev][1]] for ev in ("old", "new")])
                for ev, (p, e) in zip(("old", "new"), outs):
                    va = masks[ev][1]
                    P[(m, ev)]["p"][va] = p; P[(m, ev)]["e"][va] = e; P[(m, ev)]["fold"][va] = k
            log(f"  [{scheme}] fold{k} done (train new={masks['new'][0].sum()} val new={masks['new'][1].sum()}) "
                f"t={time.time()-t0:.0f}s")
        R = {}
        for ev in ("old", "new"):
            for m in specs:
                S = P[(m, ev)]; mm = S["fold"] >= 0
                y, fold, r1 = D[ev]["y"][mm], S["fold"][mm], D[ev]["r1"][mm]
                p, e = S["p"][mm], S["e"][mm]
                if m == "OLD":
                    for rn, pr in rules_old(p, r1, e).items():
                        R[f"{rn}(old-mix model) on {ev}"] = summ(y, pr, fold)
                    R[f"const0.1 on {ev}"] = summ(y, np.full_like(y, 0.1), fold)
                else:
                    R[f"{m}_raw on {ev}"] = summ(y, np.clip(e, 0, 1), fold)
                    R[f"{m}_v4rule on {ev}"] = summ(y, np.clip(np.where(e >= 0.10, e, 0), 0, 1), fold)
                # nested recal (v6 family, w=1) tuned on 4 folds of the same eval set
                nest = np.zeros_like(y)
                for k in range(5):
                    q = tune_v6(e[fold != k], y[fold != k])
                    nest[fold == k] = v6fam(e[fold == k], q)
                R[f"{m}_nested_recal on {ev}"] = summ(y, nest, fold)
                prm = tune_v6(e, y)
                R[f"{m}_recal_inplace on {ev}"] = dict(summ(y, v6fam(e, prm), fold), params=[float(x) for x in prm])
                oof[f"{scheme}|{m}|{ev}"] = dict(e=e, p=p, y=y, fold=fold)
        results[scheme] = R
        log(f"== {scheme} ==")
        for kname, v in R.items():
            log(f"  {kname:38s} pooled={v['pooled']:.4f} worst={v['worst']:.4f} mean={v['mean']:.3f} "
                f"zero={v['zero']:.3f} folds={v['folds']}" + (f" params={v['params']}" if 'params' in v else ""))
    np.savez_compressed(REPORTS / f"oof_{a.tag}.npz", **{k.replace("|", "__") + "__" + kk: vv
                                                          for k, d in oof.items() for kk, vv in d.items()})

    # ---- freeze recal params on site_x_vessel OOF (own mixes only) ----
    # V7: v6-family recal tuned on old+new site x vessel OOF pooled (robust to mixer choice)
    # V8: hedge = 0.5*(V7 ens + OLD v4-style ens), recal tuned the same way
    def pooled(m, blend_old=False):
        es, ys = [], []
        for ev in ("old", "new"):
            e = oof[f"site_x_vessel|{m}|{ev}"]["e"]
            if blend_old:
                e = 0.5 * (e + oof[f"site_x_vessel|OLD|{ev}"]["e"])
            es.append(e); ys.append(oof[f"site_x_vessel|{m}|{ev}"]["y"])
        return np.concatenate(es), np.concatenate(ys)
    frozen = {"V7": [float(x) for x in tune_v6(*pooled("V7"))],
              "V8": [float(x) for x in tune_v6(*pooled("V7", True))]}
    log(f"FROZEN recal params (w,c,k,t): {frozen}")

    log("Fitting final models on all mixes; frozen Test inference...")
    import pandas as pd
    ids, db_te, sample = tv.load_test()
    X22_te, Xall_te, r1_te = feats(db_te)
    fin = {}
    for m in ("OLD", "V7"):
        trs, fk = specs[m]
        Xtr = np.vstack([D[md][fk] for md in trs]); ytr = np.concatenate([D[md]["y"] for md in trs])
        ftr = np.concatenate([D[md]["f"] for md in trs])
        (fin[m],) = fit_pred(Xtr, ytr, ftr, [X22_te if fk == "X22" else Xall_te])
    p7, e7 = fin["V7"]; pO, eO = fin["OLD"]
    s6 = pd.read_csv(SUBS / "sub_v6_recal.csv")["share_added_vessel"].to_numpy()
    s5 = pd.read_csv(SUBS / "sub_v5_blend.csv")["share_added_vessel"].to_numpy()
    cands = {f"sub_{a.tag}_mixer.csv": (v6fam(e7, frozen["V7"]), np.clip(0.5 * p7 + 0.5 * e7, 0, 1)),
             f"sub_{a.tag.replace('v7', 'v8')}_blend.csv": (v6fam(0.5 * (e7 + eO), frozen["V8"]),
                                                          np.clip(0.25 * (p7 + e7 + pO + eO), 0, 1)),
             f"sub_{a.tag}_mixer_raw_diag.csv": (np.clip(e7, 0, 1), np.clip(0.5 * p7 + 0.5 * e7, 0, 1))}
    test = {}
    outdir = REPORTS / "v7_candidates"; outdir.mkdir(exist_ok=True)
    for name, (sh, sc) in cands.items():
        sub = sample.copy()
        sub["share_added_vessel"] = np.clip(sh, 0, 1)
        sub["score_added_vessel"] = sc
        path = outdir / name
        sub.to_csv(path, index=False)
        chk = tv.verify_submission(path, sample)
        test[name] = dict(mean=float(sh.mean()), zero=float((sh == 0).mean()), median=float(np.median(sh)),
                          p90=float(np.percentile(sh, 90)), rmse_vs_0p1=rmse(sh, 0.1),
                          corr_v6=float(np.corrcoef(sh, s6)[0, 1]), rmse_vs_v6=rmse(sh, s6),
                          corr_v5=float(np.corrcoef(sh, s5)[0, 1]),
                          checks_passed=bool(chk["all_passed"]))
        log(f"  {name}: {test[name]}")
    test["old_model_refit_raw_mean"] = float(eO.mean())
    payload = dict(tag=a.tag, ext=a.ext, n_mix=a.n, seed=SEED, n_vtuad=n_clip,
                   compliance=dict(no_clip_matching=True, public_lb_used=False, test_used_for="frozen inference + format checks only",
                                   data="SA backgrounds + VTUAD v1.3.2 (DOI 10.5281/zenodo.23037895, CC BY 4.0) + physics-family methods"),
                   label_stats={md: dict(mean=float(D[md]["y"].mean()), zero=float((D[md]["y"] == 0).mean())) for md in D},
                   results=results, frozen=frozen, test=test, feature_names=unmix.FEATURE_NAMES + fx.EXTRA_NAMES,
                   elapsed_sec=time.time() - t0)
    (REPORTS / f"{a.tag}_metrics.json").write_text(json.dumps(payload, indent=1, default=str))
    log(f"Done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
