#!/usr/bin/env python3
"""Figures for the real-window response analysis (run after src/sa_real_eval.py).
Writes fig01 (two-panel station map; overwrites the single-panel version from
sa_relative_activity_maps.py), fig09 (site response + feature gain), fig10 (real cases)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RE = ROOT / "reports" / "real_eval"
FIG = ROOT / "writeup" / "figures"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "savefig.dpi": 200, "savefig.bbox": "tight"})
res = json.load(open(RE / "real_eval_summary.json"))
meta = pd.read_csv(RE / "real_window_predictions.csv")
db = np.load(RE / "real_windows_db.npy")
ps = pd.DataFrame(res["per_site"])
st = pd.read_csv(ROOT / "data" / "stations.csv")
st["sid"] = st["site"].str.extract(r"^(\d+)", expand=False).astype(int)
NAME = {1: "Richards Bay", 2: "Durban", 3: "Cape Recife", 4: "Bird Island", 5: "St Croix", 6: "Riy Banks",
        7: "St Francis", 9: "Fish Hoek", 10: "Sea Point", 13: "Saldanha Bay"}
sid_of = lambda s: int(s.split("_")[0])
ps["sid"] = ps["site"].map(sid_of)
ps["name"] = ps["sid"].map(NAME)

# median mid-high level per site, from the maps script's summary file
tab = {sid_of(d["stem"]): d["mh_median"] for d in json.load(open(FIG / "sa_activity_summary.json"))}
OFF = {1: (-10, 6), 2: (6, -9), 3: (-12, -12), 4: (6, 6), 5: (-12, 8), 6: (6, -11), 7: (-12, -9), 9: (6, -9), 10: (-14, 4), 13: (6, 5)}
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
panels = [("(a) Median mid-high level, export dB (relative)", lambda s: tab[s], "YlOrRd", (58, 92)),
          ("(b) Real windows flagged by the model, fraction\n(response to unlabelled data, not vessel presence)",
           lambda s: float(ps.loc[ps.sid == s, "flagged"].iloc[0]), "Blues", (0, 0.8))]
for ax, (title, fn, cm, (lo, hi)) in zip(axes, panels):
    for _, r in st.iterrows():
        s = int(r["sid"]); v = fn(s)
        c = plt.get_cmap(cm)((v - lo) / (hi - lo))
        ax.scatter(r["longitude_candidate"], r["latitude_candidate"], s=75, c=[c], edgecolor="k", lw=0.6, zorder=3)
        ax.annotate(str(s), (r["longitude_candidate"], r["latitude_candidate"]), textcoords="offset points",
                    xytext=OFF.get(s, (5, 5)), fontsize=7, fontweight="bold")
        if pd.notna(r["longitude_alternative"]):
            ax.scatter(r["longitude_alternative"], r["latitude_alternative"], s=60, facecolors="none",
                       edgecolors="k", linestyles="--", zorder=3)
    ax.set_xlim(16, 34); ax.set_ylim(-35.4, -28.2)
    ax.set_xlabel("Longitude (deg E)"); ax.set_ylabel("Latitude (deg)"); ax.set_title(title, fontsize=8)
    ax.grid(alpha=0.25)
    sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(lo, hi)); fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02)
key = "; ".join(f"{k} {v}" for k, v in NAME.items())
fig.text(0.5, -0.06, "Site key: " + key + ".\nOpen dashed circle: alternative Station 13 position. Working coordinates, not verified recorder positions.",
         ha="center", fontsize=6.5)
fig.tight_layout(); fig.savefig(FIG / "fig01_station_map_relative_activity.png"); plt.close(fig)

# ---------- fig09: site response + feature gain ----------
fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.5), gridspec_kw={"width_ratios": [1.7, 1]})
order = ps.sort_values("flagged").reset_index(drop=True)
x = np.arange(len(order)); w = 0.2
ci = np.array(order["flagged_ci"].tolist()) if isinstance(order["flagged_ci"].iloc[0], list) else None
a.bar(x - 1.5 * w, order["flagged"], w, yerr=[order["flagged"] - ci[:, 0], ci[:, 1] - order["flagged"]], color="#1f4e79", capsize=1.5, label="Model (floor 0.10)")
a.bar(x - 0.5 * w, order["minute_shuffle_flagged"], w, color="#7fb2e5", label="Control: minutes shuffled")
a.bar(x + 0.5 * w, order["band_shuffle_flagged"], w, color="#e08a3c", label="Control: bands shuffled")
a.bar(x + 1.5 * w, order["baseline_flagged"], w, color="0.65", label="Baseline: excess over median $\\geq 0.10$")
a.set_xticks(x); a.set_xticklabels([f"{n}\n(n={k})" for n, k in zip(order["name"], order["n"])], rotation=60, ha="right", fontsize=6.5)
a.set_ylabel("Fraction of real 15-min windows flagged"); a.set_ylim(0, 1.02)
a.set_title("(a) Held-out-site response on real windows (95% cluster-bootstrap CI)", fontsize=8)
a.legend(fontsize=6.5, loc="upper left"); a.grid(axis="y", alpha=0.25)
fg = res["feature_gain_share_lgbm_mean_over_folds"][:10][::-1]
b.barh([f[0] for f in fg], [f[1] for f in fg], color="#1f4e79")
b.set_xlabel("Share of LightGBM split gain (mean of 5 fold models)"); b.set_title("(b) Which features drive the model", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fig09_site_response_and_features.png"); plt.close(fig)

# ---------- fig10: real cases ----------
cont = meta[~meta["site"].isin(["07_St_Francis", "06_Riy_Banks"])]
top_model = cont.sort_values("pred_share_raw", ascending=False).head(3)
unfl = cont[cont["flag"] == 0].sort_values("contrast_db", ascending=False).head(3)
sel = [(r, "model-flagged") for _, r in top_model.iterrows()] + [(r, "baseline-high, model silent") for _, r in unfl.iterrows()]
fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.6))
rows_out = []
for ax, (r, tag) in zip(axes.ravel(), sel):
    i = int(r.name)
    im = ax.imshow(db[i].T, origin="lower", aspect="auto", cmap="magma", extent=[-0.5, 14.5, -0.5, 24.5],
                   vmin=np.nanpercentile(db[i], 5), vmax=np.nanpercentile(db[i], 99.5))
    nm = NAME[sid_of(r["site"])]
    ax.set_title(f"{nm}, {r['start']} (export clock)\n{tag}\nmodel {r['pred_share_raw']:.2f}; excess-baseline "
                 f"{r['baseline_excess_share']:.2f}; contrast {r['contrast_db']:.0f} dB", fontsize=6.5)
    ax.set_yticks([0, 9, 16, 24]); ax.set_yticklabels(["31.6", "251", "2k", "7.9k"], fontsize=6)
    ax.set_xticks([0, 7, 14]); ax.set_xlabel("Minute in window", fontsize=7); ax.set_ylabel("Band centre (Hz)", fontsize=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02); cb.set_label("export dB (rel.)", fontsize=6); cb.ax.tick_params(labelsize=6)
    rows_out.append(dict(tag=tag, site=r["site"], recorder=r["recorder"], start=r["start"], row_index=int(r["row_index"]),
                         model=float(r["pred_share_raw"]), baseline=float(r["baseline_excess_share"]), contrast_db=float(r["contrast_db"])))
fig.tight_layout(); fig.savefig(FIG / "fig10_real_cases_model_vs_baseline.png"); plt.close(fig)
(RE / "fig10_case_windows.json").write_text(json.dumps(rows_out, indent=1))
print("figures written")
