import sys, numpy as np, lightgbm as lgb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
import train_v10 as t10, train_v3_v4 as tv
OUT = ROOT / 'reports' / 'pessim'; TRS = 'OLD_A,OLD_AS2,BTRAIN,BTRAINS2,BTRAIN5,BTRAIN5S2'.split(',')
X = np.concatenate([np.load(OUT / f'feat_train_{t}.npz')['X582'] for t in TRS]); y = np.concatenate([np.load(OUT / f'train_{t}.npz')['y'] for t in TRS])
ids, tdb, _ = tv.load_test(); T = t10.features(tdb.astype(np.float32)); ps = []
for seed in (4, 5):
    P = dict(objective='regression', learning_rate=0.04, num_leaves=127, min_data_in_leaf=60, feature_fraction=0.5,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, num_threads=8, verbose=-1, seed=seed)
    ps.append(np.clip(lgb.train(P, lgb.Dataset(X, y), num_boost_round=1000).predict(T), 0, 1)); print(seed, ps[-1].mean(), flush=True)
np.savez(OUT / 'test_CAT4_seeds45.npz', ids=np.array(ids).astype(str), LGB582=np.mean(ps, 0))
