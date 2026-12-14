# Period-holdout LightGBM (v10a recipe) + blend weight vs CNN, chosen on OWN synthetic validation only.
import sys, json, numpy as np, lightgbm as lgb
sys.path.insert(0, 'src'); import train_v10 as t10
from train_v10_cnn import gen
bg, bsite = t10.sa_backgrounds(np.random.default_rng(7)); clips, idx = t10.load_clips()
hulls = idx.hull_id.unique(); hperm = np.random.default_rng(11).permutation(len(hulls))
hfold = {h: int(i % 5) for i, h in zip(hperm, hulls)}; cf = idx.hull_id.map(hfold).to_numpy()
sfold = np.array([t10.SITE_FOLD[s] for s in bsite])
late = np.zeros(len(bg), bool)
for s in np.unique(bsite):
    ii = np.where(bsite == s)[0]; late[ii[int(0.7 * len(ii)):]] = True
vr = np.random.default_rng(99)
Vs, ys = gen(8000, bg, sfold, clips, np.ones(len(clips), bool), late, vr, 0.5)
Vh, yh = gen(8000, bg, sfold, clips, cf == 0, late, vr, 0.5)
d = np.load('reports/v10_cache/val_v10cnn_period.npz')
print('val regenerated identical:', np.allclose(ys, d['ys']), np.allclose(yh, d['yh']), flush=True)
Dt, yt = gen(int(sys.argv[1]) if len(sys.argv) > 1 else 80000, bg, sfold, clips, cf != 0, ~late, np.random.default_rng(1234), 0.5)
params = dict(objective="regression", learning_rate=0.05, num_leaves=127, min_data_in_leaf=40, feature_fraction=0.5,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=3, verbose=-1, seed=1010)
m = lgb.train(params, lgb.Dataset(t10.features(Dt), yt), num_boost_round=1200)
gs = np.clip(m.predict(t10.features(Vs)), 0, 1); gh = np.clip(m.predict(t10.features(Vh)), 0, 1)
sc = lambda p, y: 1 - float(np.sqrt(np.mean((p - y) ** 2)))
out = {'lgb_period': [sc(gs, ys), sc(gh, yh)], 'cnn_period': [sc(d['ps'], ys), sc(d['ph'], yh)], 'blend': {}}
for w in np.arange(0, 1.01, 0.1):
    out['blend'][f'{w:.1f}'] = [sc(w * d['ps'] + (1 - w) * gs, ys), sc(w * d['ph'] + (1 - w) * gh, yh)]
print(json.dumps(out, indent=1)); json.dump(out, open('reports/period_lgb_blend.json', 'w'), indent=1)
