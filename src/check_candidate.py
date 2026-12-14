import sys, pandas as pd, numpy as np
t = pd.read_csv('data/Test.csv', usecols=[0]); v6 = pd.read_csv('submissions/sub_v6_recal.csv')
for f in sys.argv[1:]:
    s = pd.read_csv(f); c = s.columns[1]
    ok = len(s) == 1500 and (s.iloc[:, 0].values == t.iloc[:, 0].values).all() and np.isfinite(s[c]).all() and s[c].between(0, 1).all()
    p = s[c].values; q = v6.iloc[:, 1].values
    print(f, 'rows', len(s), 'format_ok', ok, 'mean %.3f med %.3f' % (p.mean(), np.median(p)), 'corr_v6 %.3f rmse_v6 %.3f' % (np.corrcoef(p, q)[0, 1], np.sqrt(((p - q) ** 2).mean())), 'v6 mean %.3f' % q.mean())
