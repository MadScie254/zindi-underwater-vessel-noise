#!/usr/bin/env python3
"""Train GBM model families per site fold on each training simulator; predict held-out sites of every eval simulator."""
import sys, time, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import train_v10 as t10, train_v3_v4 as tv, train_v5_v6 as t56, unmix  # noqa
import lightgbm as lgb
OUT = ROOT / "reports" / "pessim"; log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
SIMS = ["OLD_T", "OLD_A", "V10", "STRESS", "BUSY", "BUSY2"]
TRAIN = sys.argv[1].split(",") if len(sys.argv) > 1 else ["OLD_T", "OLD_A", "V10", "MIX"]

def load(kind, nm):
    z = np.load(OUT / f"{kind}_{nm}.npz"); c = OUT / f"feat_{kind}_{nm}.npz"
    if c.exists():
        f = np.load(c); X22, X582 = f["X22"], f["X582"]
    else:
        X22, _ = unmix.extract_many(z["D"].astype(np.float64), log_every=100000); X22 = tv.winsorize(X22)
        X582 = t10.features(z["D"]); np.savez_compressed(c, X22=X22, X582=X582)
    return dict(y=z["y"], sf=z["sf"], X22=X22, X582=X582)

EV = {nm: load("eval", nm) for nm in SIMS}; log("eval feats ready")
TR = {nm: load("train", nm) for nm in (["OLD_T", "OLD_A", "V10"] if "MIX" in TRAIN else TRAIN)}
if "MIX" in TRAIN: TR["MIX"] = {k: np.concatenate([TR["OLD_A"][k], TR["V10"][k]]) for k in ("y", "sf", "X22", "X582")}
log("train feats ready")
P = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.5,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=6, verbose=-1, seed=1)
for T in TRAIN:
    d = TR[T]; res = {}
    for nm in SIMS: res[f"GBM22|{nm}"] = np.full(len(EV[nm]["y"]), np.nan); res[f"LGB582|{nm}"] = np.full(len(EV[nm]["y"]), np.nan)
    for k in range(5):
        tr = d["sf"] != k; f = (d["y"][tr] > 0).astype(int)
        clf, models = t56.fit_all(d["X22"][tr], d["y"][tr], f)
        m = lgb.train(P, lgb.Dataset(d["X582"][tr], d["y"][tr]), num_boost_round=600)
        for nm in SIMS:
            va = EV[nm]["sf"] == k
            res[f"GBM22|{nm}"][va] = t56.predict_all(clf, models, EV[nm]["X22"][va])[1]
            res[f"LGB582|{nm}"][va] = np.clip(m.predict(EV[nm]["X582"][va]), 0, 1)
        log(f"{T} fold {k} done")
    np.savez_compressed(OUT / f"pred_gbm_{T}.npz", **{k.replace("|", "__"): v for k, v in res.items()})
    for nm in SIMS:
        y = EV[nm]["y"]
        log(f"[{T}] on {nm}: GBM22 {1-np.sqrt(np.mean((res[f'GBM22|{nm}']-y)**2)):.4f}  LGB582 {1-np.sqrt(np.mean((res[f'LGB582|{nm}']-y)**2)):.4f}")
