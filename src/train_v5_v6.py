#!/usr/bin/env python3
"""v5 (validation-tuned v3/v4 score blend + shrink) and v6 (conservative
shrink-to-prior recalibration).

Compliance: identical data policy to train_v3_v4.py -- released SA backgrounds
+ declared VTUAD v1.3.2 subset (13 clips) + declared physics-family spectra.
No clip-matching; Test.csv is used only for frozen inference at the very end.
All blend weights / scales / thresholds are tuned on OUR OWN out-of-fold
validation where both the SA site AND the vessel source are held out
("double-held-out"), because Test passages come from vessels we never saw.
Public-LB scores are NOT used anywhere in this file.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import unmix  # noqa: E402
import train_v3_v4 as tv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SUBS, REPORTS = ROOT / "submissions", ROOT / "reports"
SEED = 2026
N_MIX = 20000
log = tv.log


def make_dataset_tracked(sa, sites, pool, n, rng, p_zero=0.62):
    db = np.zeros((n, 15, 25)); y = np.zeros(n); f = np.zeros(n, int)
    g = np.empty(n, dtype=object); src = np.zeros(n, int)
    for i in range(n):
        j = int(rng.integers(0, len(sa)))
        k = int(rng.integers(0, len(pool)))
        db[i], y[i], f[i] = tv.mix_one(sa[j], pool[k][0], rng, p_zero=p_zero)
        g[i] = sites[j]; src[i] = k
    return db, y, f, g, src


def fit_all(X, y, f):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    clf = Pipeline([("sc", StandardScaler()),
                    ("lr", LogisticRegression(max_iter=1000, class_weight="balanced",
                                              C=0.7, random_state=tv.SEED))])
    clf.fit(X, f)
    models, _, _ = tv.fit_gbms(X, y, X[:5])
    return clf, models


def predict_all(clf, models, X):
    p = clf.predict_proba(X)[:, 1]
    ens = np.mean([np.clip(models[m].predict(X), 0, 1) for m in ("lgbm", "xgb", "cat")], 0)
    return p, ens


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---- candidate families (all params set on validation only) ----------------
def v5_pred(P, w, a3, k, t):
    p, r1, ens = P
    u3 = np.clip(a3 * p * r1, 0, 1)
    blend = w * ens + (1 - w) * u3
    gate = w * ens + (1 - w) * p * (u3 > 0)       # blended detection score
    return np.clip(np.where(blend >= t, k * blend, 0.0), 0, 1), gate


def v6_pred(P, w, c, k, t):
    """Shrink toward a constant prior c; hard zero only for very low blends."""
    p, r1, ens = P
    blend = w * ens + (1 - w) * np.clip(0.7 * p * r1, 0, 1)
    out = c + k * (blend - c)
    return np.clip(np.where(blend >= t, out, 0.0), 0, 1)


V5_GRID = [(w, a3, k, t) for w in np.linspace(0, 1, 11) for a3 in (0.5, 0.6, 0.7, 0.8, 0.9)
           for k in np.round(np.arange(0.5, 1.21, 0.05), 2) for t in (0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.15)]
V6_GRID = [(w, c, k, t) for w in (0.3, 0.5, 0.7, 1.0) for c in (0.0, 0.05, 0.1, 0.15)
           for k in np.round(np.arange(0.4, 1.01, 0.05), 2) for t in (0.0, 0.02, 0.05, 0.1)]


def tune(P, y, fam, grid, slack=0.002, conservative_idx=2):
    """Min RMSE; within slack prefer smaller shrink k (more conservative)."""
    res = []
    for prm in grid:
        pr = fam(P, *prm)
        pr = pr[0] if isinstance(pr, tuple) else pr
        res.append((rmse(pr, y), prm))
    best = min(r[0] for r in res)
    cand = [r for r in res if r[0] <= best + slack]
    pick = min(cand, key=lambda r: (r[1][conservative_idx], r[0]))
    return pick[1], best, pick[0]


def metrics(y, f, pr, score=None):
    from sklearn.metrics import roc_auc_score
    d = dict(one_m_rmse=1 - rmse(pr, y), rmse=rmse(pr, y), mean=float(pr.mean()),
             zero=float((pr == 0).mean()), rmse_vs_0p1=rmse(pr, 0.1),
             y_mean=float(y.mean()), y_rmse_vs_0p1=rmse(y, 0.1),
             recall=float(((pr > 0.02) & (f == 1)).sum() / max((f == 1).sum(), 1)),
             fa=float(((pr > 0.02) & (f == 0)).sum() / max((f == 0).sum(), 1)))
    if score is not None:
        d["auc"] = float(roc_auc_score(f, score))
    return d


def fmt(name, m):
    return (f"  {name:26s} 1-RMSE={m['one_m_rmse']:.4f} RMSE={m['rmse']:.4f} mean={m['mean']:.3f} "
            f"zero={m['zero']:.3f} rec={m['recall']:.3f} FA={m['fa']:.3f} RMSE(.,0.1)={m['rmse_vs_0p1']:.4f}")


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    sa, sites = tv.load_sa_windows()
    clips = tv.load_vtuad_clips()
    pool = clips + tv.physics_families(rng, n=12)
    log(f"pool: {len(clips)} VTUAD + 12 physics = {len(pool)} vessel sources")
    db, y, f, g, src = make_dataset_tracked(sa, sites, pool, N_MIX, rng)
    log(f"mixes={N_MIX} y mean={y.mean():.3f} zero={(y==0).mean():.3f} RMSE(y,0.1)={rmse(y,0.1):.4f}")
    X, r1 = unmix.extract_many(db, log_every=5000)
    X = tv.winsorize(X)

    # fold assignment: site folds (GroupKFold) x vessel-source folds
    site_fold = np.zeros(N_MIX, int)
    for k, (_, va) in enumerate(GroupKFold(n_splits=5).split(X, y, groups=g)):
        site_fold[va] = k
    perm = np.random.default_rng(SEED + 1).permutation(len(pool))
    src_fold_of = {int(s): i % 5 for i, s in enumerate(perm)}
    src_fold = np.array([src_fold_of[int(s)] for s in src])
    # zero (no-addition) mixes: random source fold so the label prior is kept
    zero_rand = np.random.default_rng(SEED + 2).integers(0, 5, N_MIX)
    src_fold = np.where(f == 1, src_fold, zero_rand)

    schemes = {}
    for scheme in ("site", "site_x_vessel"):
        oof_p = np.full(N_MIX, np.nan); oof_e = np.full(N_MIX, np.nan)
        fold_id = np.full(N_MIX, -1)
        for k in range(5):
            if scheme == "site":
                va = site_fold == k; tr = ~va
            else:
                va = (site_fold == k) & (src_fold == k)
                tr = (site_fold != k) & ((f == 0) | (src_fold != k))
                tr &= ~((f == 0) & (src_fold == k))  # keep train/val disjoint in zero noise too
            clf, models = fit_all(X[tr], y[tr], f[tr])
            p, e = predict_all(clf, models, X[va])
            oof_p[va], oof_e[va], fold_id[va] = p, e, k
            log(f"  [{scheme}] fold{k}: train={tr.sum()} val={va.sum()} "
                f"sites={sorted(set(g[va]))}")
        m = fold_id >= 0
        schemes[scheme] = dict(m=m, p=oof_p, e=oof_e, fold=fold_id)
        np.savez(REPORTS / f"oof_{scheme}.npz", m=m, p=oof_p, e=oof_e, fold=fold_id, r1=r1, y=y, f=f, g=g.astype(str), src=src)

    out = {}
    for scheme, S in schemes.items():
        m = S["m"]; P = (S["p"][m], r1[m], S["e"][m]); yy, ff, fold = y[m], f[m], S["fold"][m]
        log(f"== OOF scheme: {scheme} (n={m.sum()}) ==")
        # reference re-implementations of frozen v3 / v4 rules
        v3 = np.clip(np.where(P[0] >= 0.75, 0.7 * P[0] * P[1], 0), 0, 1)
        v4 = np.clip(np.where(P[2] >= 0.10, P[2], 0), 0, 1)
        const = np.full_like(yy, 0.1)
        R = {"v3_rule": metrics(yy, ff, v3, P[0]), "v4_rule": metrics(yy, ff, v4, P[2]),
             "const0.1": metrics(yy, ff, const)}
        prm5, _, _ = tune(P, yy, v5_pred, V5_GRID)
        prm6, _, _ = tune(P, yy, v6_pred, V6_GRID)
        R["v5_tuned_inplace"] = metrics(yy, ff, v5_pred(P, *prm5)[0], P[2])
        R["v6_tuned_inplace"] = metrics(yy, ff, v6_pred(P, *prm6), P[2])
        # honest nested estimate: tune on 4 folds, score the 5th
        n5 = np.zeros_like(yy); n6 = np.zeros_like(yy)
        for k in range(5):
            a, b = fold != k, fold == k
            Pa = tuple(x[a] for x in P); Pb = tuple(x[b] for x in P)
            q5, _, _ = tune(Pa, yy[a], v5_pred, V5_GRID)
            q6, _, _ = tune(Pa, yy[a], v6_pred, V6_GRID)
            n5[b] = v5_pred(Pb, *q5)[0]; n6[b] = v6_pred(Pb, *q6)
        R["v5_nested"] = metrics(yy, ff, n5, P[2]); R["v6_nested"] = metrics(yy, ff, n6, P[2])
        for kname, mm in R.items():
            log(fmt(kname, mm))
        log(f"  v5 params (w,a3,k,t)={prm5}   v6 params (w,c,k,t)={prm6}")
        out[scheme] = dict(metrics=R, v5_params=[float(x) for x in prm5],
                           v6_params=[float(x) for x in prm6])

    # ---- freeze: params from the double-held-out scheme ----------------------
    prm5 = tuple(out["site_x_vessel"]["v5_params"])
    prm6 = tuple(out["site_x_vessel"]["v6_params"])
    log(f"FROZEN v5={prm5}  v6={prm6}; fitting final models on all {N_MIX} mixes")
    clf, models = fit_all(X, y, f)

    log("Frozen inference on Test.csv (no tuning beyond this point)...")
    ids, db_te, sample = tv.load_test()
    X_te, r1_te = unmix.extract_many(db_te, log_every=500)
    X_te = tv.winsorize(X_te)
    p_te, e_te = predict_all(clf, models, X_te)
    P_te = (p_te, r1_te, e_te)
    s5, gate5 = v5_pred(P_te, *prm5)
    s6 = v6_pred(P_te, *prm6)
    score = np.clip(0.5 * p_te + 0.5 * e_te, 0, 1)

    test = {}
    for name, sh in (("sub_v5_blend.csv", s5), ("sub_v6_recal.csv", s6)):
        sub = sample.copy()
        sub["share_added_vessel"] = np.clip(sh, 0, 1)
        sub["score_added_vessel"] = score
        path = SUBS / name
        sub.to_csv(path, index=False)
        chk = tv.verify_submission(path, sample)
        test[name] = dict(mean=float(sh.mean()), zero=float((sh == 0).mean()),
                          median=float(np.median(sh)), p90=float(np.percentile(sh, 90)),
                          rmse_vs_0p1=rmse(sh, 0.1), checks_passed=chk["all_passed"])
        log(f"Wrote {path} checks={chk['all_passed']} mean={sh.mean():.4f} zero={(sh==0).mean():.3f} "
            f"RMSE(.,0.1)={rmse(sh,0.1):.4f}")
    # post-hoc moments of earlier files for comparison
    import pandas as pd
    for old in ("sub_v3_unmix.csv", "sub_v4_ensemble.csv"):
        sh = pd.read_csv(SUBS / old)["share_added_vessel"].to_numpy()
        test[old] = dict(mean=float(sh.mean()), zero=float((sh == 0).mean()),
                         median=float(np.median(sh)), p90=float(np.percentile(sh, 90)),
                         rmse_vs_0p1=rmse(sh, 0.1))
    s4 = pd.read_csv(SUBS / "sub_v4_ensemble.csv")["share_added_vessel"].to_numpy()
    test["corr_v5_v4"] = float(np.corrcoef(s5, s4)[0, 1])
    test["corr_v6_v4"] = float(np.corrcoef(s6, s4)[0, 1])
    test["corr_v5_v6"] = float(np.corrcoef(s5, s6)[0, 1])
    payload = dict(compliance=dict(no_clip_matching=True, public_lb_used=False,
                                   tuning="double-held-out (site x vessel source) OOF on own mixes",
                                   data="SA released backgrounds + VTUAD v1.3.2 13-clip subset + physics families"),
                   n_mix=N_MIX, seed=SEED, oof=out, frozen=dict(v5=prm5, v6=prm6), test=test,
                   elapsed_sec=time.time() - t0)
    (REPORTS / "v5_v6_metrics.json").write_text(json.dumps(payload, indent=2, default=str))
    log(json.dumps(test, indent=1))
    log(f"Done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
