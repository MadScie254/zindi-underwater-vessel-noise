#!/usr/bin/env python3
"""v9: beat v6 on the OLD-mixer site × vessel protocol.

Changes vs v6/v7, all declared:
  * Vessel pool adds a seeded subset of other VTUAD v1.3.2 classes from the
    same DOI 10.5281/zenodo.23037895 (CC BY 4.0), held out by source in CV.
    Original 13-clip subset is kept. HearMyShip unused.
  * Union features: unmix.py (v4) + features_v7.py (per-window only).
  * Train on old mixer, and a weighted old+new union; bag two GBM seeds.
  * Blend / shrink weights are tuned nested on old-mixer site×vessel OOF only.
    Public scores and Test.csv are never used for tuning. No clip-matching.
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import unmix  # noqa: E402
import train_v3_v4 as tv  # noqa: E402
import train_v5_v6 as t56  # noqa: E402
import train_v7 as t7  # noqa: E402
import mixer_v7 as mx  # noqa: E402
import features_v7 as fx  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SUBS, REPORTS, DATA = ROOT / "submissions", ROOT / "reports", ROOT / "data"
log, rmse = tv.log, t56.rmse
SITE_FOLD = t7.SITE_FOLD
V6_GRID_W1 = t7.V6_GRID_W1


def winsor_all(X22, Xe):
    X22 = tv.winsorize(X22)
    Xe = np.array(Xe, dtype=np.float64, copy=True)
    Xe[~np.isfinite(Xe)] = 0.0
    # generous fixed clips (not estimated from Test)
    np.clip(Xe, -80.0, 80.0, out=Xe)
    return X22, np.hstack([X22, Xe])


def feats(db):
    X, r1 = unmix.extract_many(db, log_every=12000)
    Xe = fx.extra_many(db)
    X, Xall = winsor_all(X, Xe)
    return X, Xall, r1


def fit_gbms(Xtr, ytr, Xvas, n_estimators=400, seeds=(42,), sample_weight=None, n_jobs=4):
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostRegressor
    bags = []
    for seed in seeds:
        lgbm = lgb.LGBMRegressor(
            n_estimators=n_estimators, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=int(seed), n_jobs=n_jobs, verbosity=-1,
        )
        lgbm.fit(Xtr, ytr, sample_weight=sample_weight)
        xg = xgb.XGBRegressor(
            n_estimators=n_estimators, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=int(seed), n_jobs=n_jobs, tree_method="hist", verbosity=0,
        )
        xg.fit(Xtr, ytr, sample_weight=sample_weight)
        cat = CatBoostRegressor(
            iterations=n_estimators, learning_rate=0.05, depth=6,
            loss_function="RMSE", random_seed=int(seed), verbose=0, thread_count=n_jobs,
        )
        cat.fit(Xtr, ytr, sample_weight=sample_weight)
        bags.append((lgbm, xg, cat))

    def predict_e(X):
        ps = []
        for lgbm, xg, cat in bags:
            ps.append(np.clip((np.clip(lgbm.predict(X), 0, 1)
                               + np.clip(xg.predict(X), 0, 1)
                               + np.clip(cat.predict(X), 0, 1)) / 3.0, 0, 1))
        return np.mean(ps, 0)

    return bags, [predict_e(X) for X in Xvas]


def fit_clf(Xtr, ftr, Xvas, sample_weight=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    clf = Pipeline([("sc", StandardScaler()),
                    ("lr", LogisticRegression(max_iter=1000, class_weight="balanced",
                                              C=0.7, random_state=42))])
    clf.fit(Xtr, ftr, lr__sample_weight=sample_weight)
    return clf, [clf.predict_proba(X)[:, 1] for X in Xvas]


def v6rule(e):
    return np.clip(np.where(e >= 0.05, 0.15 + 0.75 * (e - 0.15), 0), 0, 1)


def nest_shrink(e, y, fold):
    nest = np.zeros_like(y)
    prms = []
    for k in range(5):
        q = t7.tune_v6(e[fold != k], y[fold != k])
        nest[fold == k] = t7.v6fam(e[fold == k], q)
        prms.append([float(x) for x in q])
    return nest, prms


def nest_blend(eA, eB, y, fold, grid=None):
    """Nested: choose blend weight + v6-family shrink on 4 folds, score 5th."""
    if grid is None:
        grid = np.round(np.linspace(0.0, 1.0, 21), 2)
    nest = np.zeros_like(y)
    chosen = []
    for k in range(5):
        tr, va = fold != k, fold == k
        best, bw, bp = 1e9, 1.0, (1.0, 0.15, 0.75, 0.05)
        for w in grid:
            prm = t7.tune_v6(w * eA[tr] + (1 - w) * eB[tr], y[tr])
            pr = t7.v6fam(w * eA[tr] + (1 - w) * eB[tr], prm)
            r = rmse(pr, y[tr])
            if r < best:
                best, bw, bp = r, float(w), prm
        nest[va] = t7.v6fam(bw * eA[va] + (1 - bw) * eB[va], bp)
        chosen.append((bw, [float(x) for x in bp]))
    return nest, chosen


def inplace_blend(eA, eB, y, grid=None):
    if grid is None:
        grid = np.round(np.linspace(0.0, 1.0, 21), 2)
    best, bw, bp = 1e9, 1.0, (1.0, 0.15, 0.75, 0.05)
    for w in grid:
        prm = t7.tune_v6(w * eA + (1 - w) * eB, y)
        r = rmse(t7.v6fam(w * eA + (1 - w) * eB, prm), y)
        if r < best:
            best, bw, bp = r, float(w), prm
    return t7.v6fam(bw * eA + (1 - bw) * eB, bp), bw, bp


def assemble(sa, sites, clips, n, seed):
    rng = np.random.default_rng(seed)
    old_phys = tv.physics_families(np.random.default_rng(seed + 10), n=12)
    new_phys = mx.physics_bank(np.random.default_rng(seed + 11), 24)
    pool = []
    for E, lab in clips:
        pool.append(dict(kind="clip", label=str(lab), E_old=E, src=("clip", E)))
    n_clip = len(pool)
    for i in range(24):
        S, lab = new_phys[i]
        Eo, labo = old_phys[i % 12]
        pool.append(dict(kind="phys", label=lab + "|" + labo, E_old=Eo, src=("phys", S)))
    perm = np.random.default_rng(seed + 1).permutation(len(pool))
    src_fold_of = {int(s): i % 5 for i, s in enumerate(perm)}
    D = {}
    for mode, off in (("old", 100), ("new", 200)):
        db, y, f, g, src = t7.build(sa, sites, pool, src_fold_of, n,
                                    np.random.default_rng(seed + off), mode)
        X22, Xall, r1 = feats(db)
        del db
        site_fold = np.array([SITE_FOLD[s] for s in g])
        sf = np.array([src_fold_of[int(s)] for s in src])
        zr = np.random.default_rng(seed + off + 2).integers(0, 5, n)
        sf = np.where(f == 1, sf, zr)
        D[mode] = dict(y=y, f=f, g=g, src=src, X22=X22, X=Xall, r1=r1,
                       site_fold=site_fold, src_fold=sf)
        log(f"  [{mode}] n={n} y mean={y.mean():.3f} zero={(y==0).mean():.3f} "
            f"RMSE(y,0.1)={rmse(y,0.1):.4f}")
    return D, pool, n_clip, src_fold_of


# name -> (train modes, feature key, n_est, seeds, w_old or None)
SPECS = {
    "BASE": (("old",), "X22", 400, (42,), None),
    "BAG22": (("old",), "X22", 600, (42, 7), None),
    "V9F": (("old",), "X", 600, (42, 7), None),
    "V9W": (("old", "new"), "X", 600, (42, 7), 3.0),
}


def run_oof(D, n, schemes=("site_x_vessel", "site")):
    oof = {}  # (scheme, model, ev) -> p,e,fold
    for scheme in schemes:
        for k in range(5):
            masks = {md: t7.fold_masks(scheme, k, D[md]["site_fold"], D[md]["src_fold"]) for md in D}
            for name, (modes, fk, n_est, seeds, w_old) in SPECS.items():
                Xs, ys, fs, ws = [], [], [], []
                for md in modes:
                    tr = masks[md][0]
                    Xs.append(D[md][fk][tr]); ys.append(D[md]["y"][tr]); fs.append(D[md]["f"][tr])
                    w = (w_old if (w_old is not None and md == "old") else 1.0)
                    ws.append(np.full(tr.sum(), w))
                Xtr, ytr, ftr, wtr = np.vstack(Xs), np.concatenate(ys), np.concatenate(fs), np.concatenate(ws)
                if w_old is None:
                    wtr = None
                evs = ("old", "new")
                Xvas = [D[ev][fk][masks[ev][1]] for ev in evs]
                _, e_list = fit_gbms(Xtr, ytr, Xvas, n_estimators=n_est, seeds=seeds, sample_weight=wtr)
                _, p_list = fit_clf(Xtr, ftr, Xvas, sample_weight=wtr)
                for ev, p, e in zip(evs, p_list, e_list):
                    va = masks[ev][1]
                    key = (scheme, name, ev)
                    if key not in oof:
                        oof[key] = dict(p=np.full(n, np.nan), e=np.full(n, np.nan), fold=np.full(n, -1))
                    oof[key]["p"][va] = p
                    oof[key]["e"][va] = e
                    oof[key]["fold"][va] = k
            log(f"  [{scheme}] fold{k} done  train_old={masks['old'][0].sum()} val_old={masks['old'][1].sum()}")
    return oof


def eval_scheme(D, oof, scheme):
    R = {}
    store = {}
    for ev in ("old", "new"):
        y = None
        E = {}
        for name in SPECS:
            S = oof[(scheme, name, ev)]
            m = S["fold"] >= 0
            if y is None:
                y, fold, r1 = D[ev]["y"][m], S["fold"][m], D[ev]["r1"][m]
                f = D[ev]["f"][m]
            e, p = S["e"][m], S["p"][m]
            E[name] = dict(e=e, p=p)
            if name == "BASE":
                rules = t7.rules_old(p, r1, e)
                for rn, pr in rules.items():
                    R[f"{rn}(BASE) on {ev}"] = t7.summ(y, pr, fold)
                R[f"const0.1 on {ev}"] = t7.summ(y, np.full_like(y, 0.1), fold)
            for tag, pr0 in (("raw", np.clip(e, 0, 1)),
                             ("v4rule", np.clip(np.where(e >= 0.10, e, 0), 0, 1)),
                             ("v5rule", np.clip(0.85 * e, 0, 1)),
                             ("v6rule", v6rule(e))):
                R[f"{name}_{tag} on {ev}"] = t7.summ(y, pr0, fold)
            nest, _ = nest_shrink(e, y, fold)
            R[f"{name}_nested_recal on {ev}"] = t7.summ(y, nest, fold)
            prm = t7.tune_v6(e, y)
            R[f"{name}_recal_inplace on {ev}"] = dict(t7.summ(y, t7.v6fam(e, prm), fold),
                                                      params=[float(x) for x in prm])
            store[(name, ev)] = dict(e=e, p=p, y=y, fold=fold, r1=r1, f=f)

        # nested / inplace blends on this eval set (reported for both; freeze uses old)
        pairs = [("BASE", "V9F"), ("BASE", "V9W"), ("V9F", "V9W"), ("BASE", "BAG22"), ("BAG22", "V9F")]
        for a, b in pairs:
            nest, ch = nest_blend(E[a]["e"], E[b]["e"], y, fold)
            R[f"blend_{a}+{b}_nested on {ev}"] = dict(t7.summ(y, nest, fold),
                                                       folds_w=[c[0] for c in ch])
            pr, w, prm = inplace_blend(E[a]["e"], E[b]["e"], y)
            R[f"blend_{a}+{b}_inplace on {ev}"] = dict(t7.summ(y, pr, fold),
                                                       w=w, params=[float(x) for x in prm])
    return R, store


def keep_pass(R):
    """Beat v6 on OLD-mixer site×vessel: pooled 1-RMSE AND nested, vs v6(BASE)."""
    v6p = R["v6(BASE) on old"]["pooled"]
    v6n = R["BASE_nested_recal on old"]["pooled"]
    cands = []
    # single-model inplace pooled vs v6 pooled, nested_recal vs v6 nested
    for name in ("BAG22", "V9F", "V9W"):
        p = R[f"{name}_recal_inplace on old"]["pooled"]
        n = R[f"{name}_nested_recal on old"]["pooled"]
        cands.append((f"{name}_recal", p, n, p > v6p + 1e-12 and n > v6n + 1e-12,
                      dict(kind="single", name=name)))
        # also raw/v5/v6rule as the 'pooled' form, with the same nested shrink
        for tag in ("raw", "v5rule", "v6rule"):
            p = R[f"{name}_{tag} on old"]["pooled"]
            cands.append((f"{name}_{tag}", p, n, p > v6p + 1e-12 and n > v6n + 1e-12,
                          dict(kind="single", name=name, tag=tag)))
    for a, b in (("BASE", "V9F"), ("BASE", "V9W"), ("V9F", "V9W"), ("BASE", "BAG22"), ("BAG22", "V9F")):
        p = R[f"blend_{a}+{b}_inplace on old"]["pooled"]
        n = R[f"blend_{a}+{b}_nested on old"]["pooled"]
        cands.append((f"blend_{a}+{b}", p, n, p > v6p + 1e-12 and n > v6n + 1e-12,
                      dict(kind="blend", a=a, b=b)))
    # new-mixer plus: v9 not worse than transferred v6
    v6_new = R["v6(BASE) on new"]["pooled"]
    out = []
    for name, p, n, ok, meta in cands:
        plus = None
        if meta["kind"] == "single":
            plus = R[f"{meta['name']}_recal_inplace on new"]["pooled"]
        else:
            plus = R[f"blend_{meta['a']}+{meta['b']}_inplace on new"]["pooled"]
        meta = dict(meta, pooled=p, nested=n, pass_=ok, new_pooled=plus,
                    new_not_worse=plus >= v6_new - 1e-4)
        out.append((name, meta))
    return v6p, v6n, v6_new, out


def fit_final(D, name, evs_te):
    modes, fk, n_est, seeds, w_old = SPECS[name]
    Xs, ys, fs, ws = [], [], [], []
    for md in modes:
        Xs.append(D[md][fk]); ys.append(D[md]["y"]); fs.append(D[md]["f"])
        w = (w_old if (w_old is not None and md == "old") else 1.0)
        ws.append(np.full(len(D[md]["y"]), w))
    Xtr, ytr, ftr, wtr = np.vstack(Xs), np.concatenate(ys), np.concatenate(fs), np.concatenate(ws)
    if w_old is None:
        wtr = None
    bags, e_list = fit_gbms(Xtr, ytr, evs_te[fk], n_estimators=n_est, seeds=seeds, sample_weight=wtr)
    clf, p_list = fit_clf(Xtr, ftr, evs_te[fk], sample_weight=wtr)
    return p_list[0], e_list[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24000)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-ext", action="store_true")
    a = ap.parse_args()
    tag = a.tag or f"v9s{a.seed}"
    t0 = time.time()
    sa, sites = tv.load_sa_windows()
    clips = tv.load_vtuad_clips()
    if not a.no_ext:
        ext = t7.load_ext()
        log(f"extended VTUAD v1.3.2 clips: {len(ext)} (same DOI, held out by source)")
        clips = clips + ext
    log(f"SA windows={len(sa)} VTUAD clips={len(clips)} n={a.n} seed={a.seed}")
    D, pool, n_clip, src_fold_of = assemble(sa, sites, clips, a.n, a.seed)
    log(f"pool: {n_clip} VTUAD + 24 physics = {len(pool)} sources")
    oof = run_oof(D, a.n)
    results = {}
    stores = {}
    for scheme in ("site_x_vessel", "site"):
        R, store = eval_scheme(D, oof, scheme)
        results[scheme] = R
        stores[scheme] = store
        log(f"== {scheme} seed={a.seed} ==")
        for k, v in R.items():
            extra = ""
            if "params" in v:
                extra += f" params={v['params']}"
            if "w" in v:
                extra += f" w={v['w']}"
            if "folds_w" in v:
                extra += f" ws={v['folds_w']}"
            log(f"  {k:44s} pooled={v['pooled']:.4f} worst={v['worst']:.4f} "
                f"mean={v['mean']:.3f} zero={v['zero']:.3f}{extra}")

    v6p, v6n, v6_new, cand = keep_pass(results["site_x_vessel"])
    log(f"KEEP vs v6(BASE) old pooled={v6p:.4f} nested={v6n:.4f}  (new v6={v6_new:.4f})")
    passed = [c for c in cand if c[1]["pass_"]]
    for name, meta in cand:
        mark = "PASS" if meta["pass_"] else "fail"
        log(f"  [{mark}] {name:28s} old pooled={meta['pooled']:.4f} nested={meta['nested']:.4f} "
            f"new={meta['new_pooled']:.4f} new_ok={meta['new_not_worse']}")

    # freeze: best passing cand on (nested, then pooled, then new), else best nested
    def rank_key(m):
        return (int(m["pass_"]), int(m["new_not_worse"]), m["nested"], m["pooled"], m["new_pooled"])
    best_name, best = max(cand, key=lambda c: rank_key(c[1]))
    log(f"BEST={best_name} {best}")

    # Test inference (frozen; not used for the keep decision)
    log("Fitting final models; frozen Test inference...")
    import pandas as pd
    ids, db_te, sample = tv.load_test()
    X22_te, Xall_te, r1_te = feats(db_te)
    te = {"X22": [X22_te], "X": [Xall_te]}
    preds = {}
    for name in SPECS:
        preds[name] = fit_final(D, name, te)  # p, e

    def share_of(meta):
        if meta["kind"] == "single":
            e = preds[meta["name"]][1]
            prm = results["site_x_vessel"][f"{meta['name']}_recal_inplace on old"]["params"]
            tag = meta.get("tag")
            if tag == "raw":
                return np.clip(e, 0, 1), e, preds[meta["name"]][0]
            if tag == "v5rule":
                return np.clip(0.85 * e, 0, 1), e, preds[meta["name"]][0]
            if tag == "v6rule":
                return v6rule(e), e, preds[meta["name"]][0]
            return t7.v6fam(e, prm), e, preds[meta["name"]][0]
        eA, eB = preds[meta["a"]][1], preds[meta["b"]][1]
        w = results["site_x_vessel"][f"blend_{meta['a']}+{meta['b']}_inplace on old"]["w"]
        prm = results["site_x_vessel"][f"blend_{meta['a']}+{meta['b']}_inplace on old"]["params"]
        e = w * eA + (1 - w) * eB
        p = 0.5 * (preds[meta["a"]][0] + preds[meta["b"]][0])
        return t7.v6fam(e, prm), e, p

    outdir = REPORTS / "v9_candidates"
    outdir.mkdir(exist_ok=True)
    s6 = pd.read_csv(SUBS / "sub_v6_recal.csv")["share_added_vessel"].to_numpy()
    test = {}
    # always write BASE-v6 (sanity) and BEST
    to_write = [("sub_%s_basev6.csv" % tag, dict(kind="single", name="BASE", tag="v6rule"))]
    to_write.append((f"sub_{tag}_best.csv", best))
    # also write top passing distinct kinds
    seen = {best_name}
    for name, meta in sorted(passed, key=lambda c: (-c[1]["nested"], -c[1]["pooled"])):
        if name in seen:
            continue
        if meta["kind"] == "blend" or meta.get("tag") is None:
            to_write.append((f"sub_{tag}_{name}.csv", meta))
            seen.add(name)
        if len(to_write) >= 4:
            break
    for fname, meta in to_write:
        sh, e, p = share_of(meta)
        sub = sample.copy()
        sub["share_added_vessel"] = np.clip(sh, 0, 1)
        sub["score_added_vessel"] = np.clip(0.5 * p + 0.5 * np.clip(e, 0, 1), 0, 1)
        path = outdir / fname
        sub.to_csv(path, index=False)
        chk = tv.verify_submission(path, sample)
        test[fname] = dict(mean=float(sh.mean()), zero=float((sh == 0).mean()),
                           median=float(np.median(sh)), p90=float(np.percentile(sh, 90)),
                           rmse_vs_0p1=rmse(sh, 0.1),
                           corr_v6=float(np.corrcoef(sh, s6)[0, 1]),
                           rmse_vs_v6=rmse(sh, s6),
                           checks_passed=bool(chk["all_passed"]),
                           meta={k: (v if not isinstance(v, (np.floating, np.integer)) else float(v))
                                 for k, v in (meta if isinstance(meta, dict) else {"note": "best"}).items()
                                 if k != "pass_" or True})
        log(f"  {fname}: { {k:test[fname][k] for k in test[fname] if k!='meta'} }")

    # save compact OOF
    np.savez_compressed(
        REPORTS / f"oof_{tag}.npz",
        **{f"{scheme}__{name}__{ev}__{kk}": oof[(scheme, name, ev)][kk][oof[(scheme, name, ev)]['fold'] >= 0]
           if kk != "fold" else oof[(scheme, name, ev)][kk][oof[(scheme, name, ev)]['fold'] >= 0]
           for scheme, name, ev in oof for kk in ("e", "p", "fold")}
        | {f"{scheme}__{name}__{ev}__y": D[ev]["y"][oof[(scheme, name, ev)]["fold"] >= 0]
           for scheme, name, ev in oof},
    )
    payload = dict(
        tag=tag, seed=a.seed, n_mix=a.n, n_vtuad=n_clip, ext=not a.no_ext,
        compliance=dict(
            no_clip_matching=True, public_lb_used=False,
            test_used_for="frozen inference + format checks only",
            data="SA backgrounds + VTUAD v1.3.2 13-clip subset + seeded extra-class subset "
                 "(DOI 10.5281/zenodo.23037895, CC BY 4.0) + physics-family methods",
        ),
        label_stats={md: dict(mean=float(D[md]["y"].mean()), zero=float((D[md]["y"] == 0).mean()),
                              rmse01=rmse(D[md]["y"], 0.1)) for md in D},
        results=results, keep=dict(v6_pooled=v6p, v6_nested=v6n, v6_new=v6_new,
                                   best=best_name, best_meta=best,
                                   passed=[n for n, m in passed]),
        test=test, elapsed_sec=time.time() - t0,
    )
    (REPORTS / f"{tag}_metrics.json").write_text(json.dumps(payload, indent=1, default=str))
    log(f"Done in {time.time()-t0:.0f}s  keep_any={bool(passed)} best={best_name}")


if __name__ == "__main__":
    main()
