#!/usr/bin/env python3
"""Generate LaTeX tables for main.tex from reports/*.json (no hand-typed numbers)."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "reports"
W = ROOT / "writeup"
NAME = {"01": "Richards Bay", "02": "Durban", "03": "Cape Recife", "04": "Bird Island", "05": "St Croix",
        "06": "Riy Banks", "07": "St Francis", "09": "Fish Hoek", "10": "Sea Point", "13": "Saldanha Bay"}

# ---- Table 2: validation (site x vessel, old mixer) vs public ----
m = {s: json.load(open(R / f"v9s{s}_metrics.json"))["results"]["site_x_vessel"] for s in ("2027", "3031")}
pub = {"const": ("0.7539", "benchmark"), "v3": ("0.7580", "TKJnZRK9"), "v4": ("0.7756", "u8xjXN5a"),
       "v5": ("0.7958", "QRcZcTeE"), "v6": ("0.7971", "vF2w7NeL"), "v9": ("0.7857", "XWhJp83E")}
f = lambda x: f"{x:.4f}"
rows = [
    ("Constant share 0.1 (starter)", "const0.1 on old", None, "const", "---"),
    ("v3 soft unmix + logistic gate", "v3(BASE) on old", None, "v3", "---"),
    ("v4 GBM ensemble + floor", "v4(BASE) on old", None, "v4", "---"),
    ("v5 shrink $k=0.85$", "v5(BASE) on old", None, "v5", "---"),
    ("v6 shrink to prior", "v6(BASE) on old", "BASE_nested_recal on old", "v6", None),
    ("v9 blend (BASE + V9F)", "blend_BASE+V9F_inplace on old", "blend_BASE+V9F_nested on old", "v9", None),
]
lines = []
for lab, key, nkey, p, _ in rows:
    a, b = m["2027"][key]["pooled"], m["3031"][key]["pooled"]
    if nkey:
        na, nb = m["2027"][nkey]["pooled"], m["3031"][nkey]["pooled"]
        nest = f"{f(na)} / {f(nb)}"
    else:
        nest = "---"
    lines.append(f"{lab} & {f(a)} / {f(b)} & {nest} & {pub[p][0]} & \\texttt{{{pub[p][1]}}} \\\\")
head = "\\begin{tabular}{lcccl}\n\\toprule\nRecipe & Pooled (2027 / 3031) & Nested (2027 / 3031) & Public & Zindi ID \\\\\n\\midrule\n"
(W / "table_validation_vs_public.tex").write_text("{\\small\n" + head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}}\n")

# ---- Table 3: real-window response ----
res = json.load(open(R / "real_eval" / "real_eval_summary.json"))
out = []
for r in sorted(res["per_site"], key=lambda r: r["site"]):
    sid = r["site"][:2]
    ci = r["flagged_ci"]
    out.append(f"{NAME[sid]} & {r['n']} & {r['n_days']} & {100*r['flagged']:.1f} ({100*ci[0]:.1f}--{100*ci[1]:.1f}) & "
               f"{100*r['minute_shuffle_flagged']:.1f} & {100*r['band_shuffle_flagged']:.1f} & {100*r['baseline_flagged']:.1f} & "
               f"{r['mean_share']:.3f} & {r['spearman_model_vs_baseline']:.2f} \\\\")
p = res["pooled"]; ci = p["flagged_ci"]
out.append("\\midrule")
out.append(f"All windows & {res['n_real_windows']} & {sum(r['n_days'] for r in res['per_site'])} & "
           f"{100*p['flagged']:.1f} ({100*ci[0]:.1f}--{100*ci[1]:.1f}) & {100*p['minute_shuffle_flagged']:.1f} & "
           f"{100*p['band_shuffle_flagged']:.1f} & {100*p['baseline_flagged']:.1f} & --- & {p['spearman_model_vs_baseline']:.2f} \\\\")
head = "{\\scriptsize\n\\begin{tabular}{lrrcrrrcr}\n\\toprule\nSite & $n$ & Rec.-days & Model \\% (95\\% CI) & Min.\\ shuf. & Band shuf. & Baseline & Mean share & $\\rho$ \\\\\n\\midrule\n"
(W / "table_real_response.tex").write_text(head + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}}\n")

meta = pd.read_csv(R / "real_eval" / "real_window_predictions.csv")
ex = meta[~meta.site.isin(["07_St_Francis", "06_Riy_Banks"])]
print("flagged excl St Francis & Riy Banks:", ex.flag.mean(), "n=", len(ex))
print(json.dumps(res["synthetic_oof_1-RMSE"], indent=1)); print(res["synthetic_oof_AUC_addition"])
print("tables written")
