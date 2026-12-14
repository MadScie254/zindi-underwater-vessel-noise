#!/usr/bin/env python3
"""Score all model replicas on the pessimistic validation (site-held-out, 4 simulators)."""
import sys, json, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "reports" / "pessim"
SIMS = ["OLD_T", "OLD_A", "V10", "STRESS", "BUSY"]; SEL = ["OLD_A", "V10", "STRESS", "BUSY"]   # OLD_T has test-derived priors: report only
EV = {nm: np.load(OUT / f"eval_{nm}.npz") for nm in SIMS}
Y = {nm: EV[nm]["y"] for nm in SIMS}; F = {nm: EV[nm]["sf"] for nm in SIMS}
sc = lambda p, y: 1 - float(np.sqrt(np.nanmean((p - y) ** 2)))
v4 = lambda e: np.where(np.isnan(e), np.nan, np.clip(np.where(e >= 0.10, e, 0), 0, 1))
v5 = lambda e: np.clip(0.85 * e, 0, 1)
v6 = lambda e: np.where(np.isnan(e), np.nan, np.clip(np.where(e >= 0.05, 0.15 + 0.75 * (e - 0.15), 0), 0, 1))
M = {}
for T in ["OLD_T", "OLD_A", "V10", "MIX"]:
    f = OUT / f"pred_gbm_{T}.npz"
    if not f.exists(): continue
    z = np.load(f)
    for fam in ["GBM22", "LGB582"]:
        M[f"{fam}@{T}"] = {nm: (z[f"{fam}__{nm}"] if f"{fam}__{nm}" in z else np.full(len(Y[nm]), np.nan)) for nm in SIMS}
for var in ["v10", "robust"]:
    fs = [OUT / f"pred_cnn_{var}_f{k}.npz" for k in range(5)]
    if any(f.exists() for f in fs):
        d = {nm: np.full(len(Y[nm]), np.nan, np.float32) for nm in SIMS}
        for k, f in enumerate(fs):
            if not f.exists(): continue
            z = np.load(f)
            for nm in SIMS:
                if nm in z: d[nm][F[nm] == k] = z[nm]
        M[f"CNN_{var}"] = d
rows = {"const0.1": {nm: np.full(len(Y[nm]), 0.1) for nm in SIMS}}
if "GBM22@OLD_T" in M:
    e = M["GBM22@OLD_T"]; rows["v4 replica (GBM22@OLD_T, v4 rule)"] = {nm: v4(e[nm]) for nm in SIMS}
    rows["v5 replica (GBM22@OLD_T, 0.85e)"] = {nm: v5(e[nm]) for nm in SIMS}
    rows["v6 replica (GBM22@OLD_T, v6 rule)"] = {nm: v6(e[nm]) for nm in SIMS}
if "GBM22@OLD_A" in M: rows["v6-compliant (GBM22@OLD_A, v6 rule)"] = {nm: v6(M["GBM22@OLD_A"][nm]) for nm in SIMS}
if "CNN_v10" in M: rows["v10 replica (CNN_v10)"] = M["CNN_v10"]
for k, v in M.items(): rows[f"raw {k}"] = v
res = {}
print(f"{'model':42s} " + " ".join(f"{s:>7s}" for s in SIMS) + "   sel_mean sel_min  worst_fold(sel)")
for name, P in rows.items():
    s = {nm: sc(P[nm], Y[nm]) for nm in SIMS}
    wf = np.nanmin([sc(P[nm][F[nm] == k], Y[nm][F[nm] == k]) for nm in SEL for k in range(5)])
    res[name] = dict(**s, sel_mean=float(np.nanmean([s[n] for n in SEL])), sel_min=float(np.nanmin([s[n] for n in SEL])), worst_fold=wf,
                     pred_mean={nm: float(np.nanmean(P[nm])) for nm in SIMS})
    print(f"{name:42s} " + " ".join(f"{s[nm]:.4f}" for nm in SIMS) + f"   {res[name]['sel_mean']:.4f}  {res[name]['sel_min']:.4f}  {wf:.4f}")
json.dump(res, open(OUT / "pessim_scores.json", "w"), indent=1)

def fold_subset(folds):
    print("\n== restricted to folds", folds, "==")
    for name, P in rows.items():
        out = []
        for nm in SIMS:
            m = np.isin(F[nm], folds); out.append(sc(P[nm][m], Y[nm][m]))
        print(f"{name:42s} " + " ".join(f"{v:.4f}" for v in out))
if len(sys.argv) > 1: fold_subset([int(x) for x in sys.argv[1].split(",")])
