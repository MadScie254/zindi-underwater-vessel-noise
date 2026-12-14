#!/usr/bin/env python3
"""Choose blend weights + shrink (c, k, t) on the pessimistic validation only (nested over site folds)."""
import sys, json, itertools, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "reports" / "pessim"
SEL = sys.argv[1].split(",") if len(sys.argv) > 1 else ["OLD_A", "STRESS", "BUSY"]
COMP = sys.argv[2].split(",") if len(sys.argv) > 2 else ["GBM22@OLD_A", "LGB582@OLD_A", "GBM22@BTRAIN", "LGB582@BTRAIN"]
ALL = ["OLD_T", "OLD_A", "V10", "STRESS", "BUSY", "BUSY2"]
AGG = __import__("os").environ.get("AGG", "mean")
EV = {nm: np.load(OUT / f"eval_{nm}.npz") for nm in ALL}
def comp(name):
    if name.startswith("CNN_"):
        var = name[4:]; d = {nm: np.full(len(EV[nm]["y"]), np.nan) for nm in ALL}
        for k in range(5):
            z = np.load(OUT / f"pred_cnn_{var}_f{k}.npz")
            for nm in ALL: d[nm][EV[nm]["sf"] == k] = z[nm]
        return d
    fam, T = name.split("@"); z = np.load(OUT / f"pred_gbm_{T}.npz"); return {nm: z[f"{fam}__{nm}"] for nm in ALL}
C = {c: comp(c) for c in COMP}
def rule(b, c, k, t): return np.clip(np.where(b >= t, c + k * (b - c), 0), 0, 1)
W = [w for w in itertools.product(*[np.arange(0, 1.01, float(__import__('os').environ.get('WSTEP', '0.25')))] * len(COMP)) if abs(sum(w) - 1) < 1e-9]
G = [(c, k, t) for c in (0.0, 0.05, 0.1, 0.15, 0.2) for k in np.round(np.arange(0.2, 1.01, 0.05), 2) for t in (0.0, 0.03, 0.06)]
def blend(w, nm, m=None):
    b = sum(wi * C[cn][nm] for wi, cn in zip(w, COMP)); return b if m is None else b[m]
def obj(w, g, folds):
    s = []
    for nm in SEL:
        m = np.isin(EV[nm]["sf"], folds); p = rule(blend(w, nm, m), *g); s.append(1 - np.sqrt(np.mean((p - EV[nm]["y"][m]) ** 2)))
    return np.mean(s)
def best(folds):
    bw, bg, bs = None, None, -1
    for w in W:
        B = {nm: blend(w, nm, np.isin(EV[nm]["sf"], folds)) for nm in SEL}
        Yf = {nm: EV[nm]["y"][np.isin(EV[nm]["sf"], folds)] for nm in SEL}
        for g in G:
            v = [1 - np.sqrt(np.mean((rule(B[nm], *g) - Yf[nm]) ** 2)) for nm in SEL]
            s = np.mean(v) if AGG == "mean" else min(v)
            if s > bs: bw, bg, bs = w, g, s
    return bw, bg, bs
# nested
nest = {nm: np.zeros(len(EV[nm]["y"])) for nm in ALL}
for k in range(5):
    w, g, _ = best([j for j in range(5) if j != k])
    for nm in ALL:
        m = EV[nm]["sf"] == k; nest[nm][m] = rule(blend(w, nm, m), *g)
w, g, s = best(list(range(5)))
full = {nm: rule(blend(w, nm), *g) for nm in ALL}
sc = lambda p, nm: 1 - float(np.sqrt(np.mean((p - EV[nm]["y"]) ** 2)))
res = dict(SEL=SEL, COMP=COMP, weights=[float(x) for x in w], rule=[float(x) for x in g], insample_obj=float(s),
           nested={nm: sc(nest[nm], nm) for nm in ALL}, frozen={nm: sc(full[nm], nm) for nm in ALL})
res["nested_sel_mean"] = float(np.mean([res["nested"][nm] for nm in SEL])); res["nested_sel_min"] = float(min(res["nested"][nm] for nm in SEL)); res["AGG"] = AGG
print(json.dumps(res, indent=1))
tag = sys.argv[3] if len(sys.argv) > 3 else "sel"
json.dump(res, open(OUT / f"select_{tag}.json", "w"), indent=1)
