#!/usr/bin/env python3
"""Fit GBM families on ALL sites of a training simulator and write frozen raw Test predictions (inference only)."""
import sys, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import train_v10 as t10, train_v3_v4 as tv, train_v5_v6 as t56, unmix  # noqa
import lightgbm as lgb
OUT = ROOT / "reports" / "pessim"
def feats(D):
    X22, _ = unmix.extract_many(D.astype(np.float64), log_every=100000); return tv.winsorize(X22), t10.features(D.astype(np.float32))
ids, tdb, _ = tv.load_test(); T22, T582 = feats(tdb)
TRS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["OLD_T", "OLD_A", "MIX"]
TR = {nm: np.load(OUT / f"feat_train_{nm}.npz") for nm in (["OLD_A", "V10"] if "MIX" in TRS else []) + [t for t in TRS if t != "MIX"]}
Y = {nm: np.load(OUT / f"train_{nm}.npz")["y"] for nm in TR}
P = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.5,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=6, verbose=-1, seed=1)
out = {}
for T in TRS:
    src = ["OLD_A", "V10"] if T == "MIX" else [T]
    X22 = np.concatenate([TR[s]["X22"] for s in src]); X582 = np.concatenate([TR[s]["X582"] for s in src]); y = np.concatenate([Y[s] for s in src])
    clf, models = t56.fit_all(X22, y, (y > 0).astype(int)); out[f"GBM22@{T}"] = t56.predict_all(clf, models, T22)[1]
    m = lgb.train(P, lgb.Dataset(X582, y), num_boost_round=600); out[f"LGB582@{T}"] = np.clip(m.predict(T582), 0, 1)
    print(T, {k: round(float(v.mean()), 3) for k, v in out.items()}, flush=True)
np.savez(OUT / ("test_gbm.npz" if len(sys.argv) == 1 else f"test_gbm_{sys.argv[1].replace(',', '_')}.npz"), ids=np.array(ids), **out)
