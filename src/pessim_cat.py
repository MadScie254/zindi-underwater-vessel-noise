#!/usr/bin/env python3
"""LGB582 on the union of training sims (per site fold + full fit with Test inference)."""
import sys, time, numpy as np, lightgbm as lgb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import train_v10 as t10, train_v3_v4 as tv  # noqa
OUT = ROOT / "reports" / "pessim"; log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
TRS = sys.argv[1].split(","); tag = sys.argv[2]; leaves = int(sys.argv[3]) if len(sys.argv) > 3 else 127; trees = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
SIMS = ["OLD_T", "OLD_A", "V10", "STRESS", "BUSY", "BUSY2"]
X = np.concatenate([np.load(OUT / f"feat_train_{t}.npz")["X582"] for t in TRS]); y = np.concatenate([np.load(OUT / f"train_{t}.npz")["y"] for t in TRS])
sf = np.concatenate([np.load(OUT / f"train_{t}.npz")["sf"] for t in TRS])
EV = {s: (np.load(OUT / f"feat_eval_{s}.npz")["X582"], np.load(OUT / f"eval_{s}.npz")) for s in SIMS}
P = dict(objective="regression", learning_rate=0.04, num_leaves=leaves, min_data_in_leaf=60, feature_fraction=0.5,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, num_threads=8, verbose=-1, seed=3)
res = {s: np.zeros(len(EV[s][1]["y"])) for s in SIMS}
for k in range(5):
    m = lgb.train(P, lgb.Dataset(X[sf != k], y[sf != k]), num_boost_round=trees)
    for s in SIMS:
        va = EV[s][1]["sf"] == k; res[s][va] = np.clip(m.predict(EV[s][0][va]), 0, 1)
    log(f"fold {k}")
np.savez_compressed(OUT / f"pred_gbm_{tag}.npz", **{f"LGB582__{s}": v for s, v in res.items()})
for s in SIMS: log(f"{tag} on {s}: {1-np.sqrt(np.mean((res[s]-EV[s][1]['y'])**2)):.4f}")
ids, tdb, _ = tv.load_test()
m = lgb.train(P, lgb.Dataset(X, y), num_boost_round=trees); pt = np.clip(m.predict(t10.features(tdb.astype(np.float32))), 0, 1)
np.savez(OUT / f"test_{tag}.npz", ids=np.array(ids).astype(str), LGB582=pt); log(f"test mean {pt.mean():.3f}")
