#!/usr/bin/env python3
"""Post-hoc cross-evaluation of frozen recal rules on saved OOF (own mixes only)."""
import sys, json, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import train_v7 as t7
tag = sys.argv[1] if len(sys.argv) > 1 else "v7"
Z = np.load(f"{__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__)))}/reports/oof_{tag}.npz", allow_pickle=True)
def get(s, m, ev): return {k: Z[f"{s}__{m}__{ev}__{k}"] for k in ("e", "p", "y", "fold")}
out = {}
for s in ("site_x_vessel", "site"):
    O = {ev: get(s, "OLD", ev) for ev in ("old", "new")}
    for m in ("V7", "V8U"):
        M = {ev: get(s, m, ev) for ev in ("old", "new")}
        cands = {f"{m}": lambda ev: M[ev]["e"], f"{m}+OLD_avg": lambda ev: 0.5 * (M[ev]["e"] + O[ev]["e"])}
        for cn, fn in cands.items():
            # nested: tune on 4 folds of BOTH eval sets pooled, score 5th of each
            nest = {ev: np.zeros_like(M[ev]["y"]) for ev in M}
            for k in range(5):
                e_tr = np.concatenate([fn(ev)[M[ev]["fold"] != k] for ev in M])
                y_tr = np.concatenate([M[ev]["y"][M[ev]["fold"] != k] for ev in M])
                q = t7.tune_v6(e_tr, y_tr)
                for ev in M:
                    b = M[ev]["fold"] == k
                    nest[ev][b] = t7.v6fam(fn(ev)[b], q)
            e_all = np.concatenate([fn(ev) for ev in M]); y_all = np.concatenate([M[ev]["y"] for ev in M])
            q_full = t7.tune_v6(e_all, y_all)
            for ev in M:
                r1 = t7.summ(M[ev]["y"], nest[ev], M[ev]["fold"])
                r2 = t7.summ(M[ev]["y"], t7.v6fam(fn(ev), q_full), M[ev]["fold"])
                out[f"{s}|{cn}|pooledtune_nested|{ev}"] = r1
                out[f"{s}|{cn}|pooledtune_frozen{tuple(float(x) for x in q_full)}|{ev}"] = r2
                print(f"{s:14s} {cn:12s} on {ev}: nested={r1['pooled']:.4f} (worst {r1['worst']:.4f}, mean {r1['mean']:.3f}, zero {r1['zero']:.3f})"
                      f" | frozen{q_full[1:]}={r2['pooled']:.4f} (worst {r2['worst']:.4f})")
    # also frozen old v6 rule for reference
    for ev in O:
        pr = t7.rules_old(O[ev]["p"], np.zeros_like(O[ev]["e"]), O[ev]["e"])["v6"]
        r = t7.summ(O[ev]["y"], pr, O[ev]["fold"]); out[f"{s}|v6_frozen|{ev}"] = r
        print(f"{s:14s} v6 frozen     on {ev}: {r['pooled']:.4f} (worst {r['worst']:.4f})")
json.dump(out, open(f"{__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__)))}/reports/{tag}_crosseval.json", "w"), indent=1)
