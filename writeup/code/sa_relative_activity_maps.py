#!/usr/bin/env python3
"""Publication-grade relative acoustic activity maps for the 10 released SA sites.

All levels are in the source-export dB convention and are framed as
relative acoustic activity, not calibrated sound pressure.  Richards Bay
-156.5 dB sentinels are treated as missing.  Station 13 has two
unresolved coordinate candidates; both are plotted.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
FIG = ROOT / "writeup" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
COMMON = [
    "TOL_31.6", "TOL_39.8", "TOL_50.1", "TOL_63.1", "TOL_79.4", "TOL_100",
    "TOL_125.9", "TOL_158.5", "TOL_199.5", "TOL_251.2", "TOL_316.2", "TOL_398.1",
    "TOL_501.2", "TOL_631", "TOL_794.3", "TOL_1000", "TOL_1258.9", "TOL_1584.9",
    "TOL_1995.3", "TOL_2511.9", "TOL_3162.3", "TOL_3981.1", "TOL_5011.9",
    "TOL_6309.6", "TOL_7943.3",
]
CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))
# mid-high 100 Hz – 8 kHz for a vessel-sensitive relative proxy
MH = slice(5, 25)
LF = slice(0, 5)


def log(msg):
    print(msg, flush=True)


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "figure.dpi": 140,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.grid": False,
    })


def load_stations():
    st = pd.read_csv(DATA / "stations.csv")
    return st


def load_site(path):
    cols = ["recorder", "t", "dur"] + COMMON
    df = pd.read_parquet(path, columns=cols)
    X = df[COMMON].to_numpy(np.float64)
    sentinel = (X <= -150)
    n_sent = int(sentinel.any(1).sum())
    X = X.copy()
    X[sentinel] = np.nan
    t = pd.to_datetime(df["t"])
    dur = df["dur"].to_numpy()
    rec = df["recorder"].to_numpy()
    return dict(X=X, t=t, dur=dur, rec=rec, n_sent=n_sent,
                n=len(df), site=path.stem)


def midhigh_db(X):
    # mean of mid-high bands in linear energy, then dB (relative)
    e = np.where(np.isfinite(X[:, MH]), 10 ** (X[:, MH] / 10.0), np.nan)
    m = np.nanmean(e, 1)
    out = np.full(len(X), np.nan)
    good = np.isfinite(m) & (m > 0)
    out[good] = 10 * np.log10(m[good])
    return out


def main():
    style()
    st = load_stations()
    files = sorted((DATA / "acoustics").glob("*.parquet"))
    sites = []
    for f in files:
        log(f"Loading {f.name}...")
        d = load_site(f)
        d["mh"] = midhigh_db(d["X"])
        # hour / month from export clock (timezone not independently verified)
        d["hour"] = d["t"].dt.hour.to_numpy()
        d["month"] = d["t"].dt.month.to_numpy()
        d["year"] = d["t"].dt.year.to_numpy()
        qc = (d["dur"] >= 55) & np.isfinite(d["mh"])
        d["qc"] = qc
        sites.append(d)
        log(f"  n={d['n']} qc={qc.sum()} sentinel_rows={d['n_sent']} "
            f"mh median={np.nanmedian(d['mh'][qc]):.1f} dB")

    # ----- Figure 1: station map -----
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    # coarse SA coastline box
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Released stations (working coordinates; relative activity)")
    # plot sites
    cmap = plt.cm.YlOrRd
    meds = [np.nanmedian(s["mh"][s["qc"]]) for s in sites]
    vmin, vmax = np.nanmin(meds), np.nanmax(meds)
    for s, med in zip(sites, meds):
        sid = int(s["site"].split("_")[0])
        row = st[st.site.str.extract(r"^(\d+)", expand=False).astype(int) == sid]
        if len(row) == 0:
            continue
        r = row.iloc[0]
        lon, lat = r.longitude_candidate, r.latitude_candidate
        color = cmap((med - vmin) / max(vmax - vmin, 1e-6))
        ax.scatter(lon, lat, s=40 + 80 * (np.log10(s["n"]) / 6),
                   c=[color], edgecolor="k", zorder=3, linewidth=0.6)
        label = r.site_name if "site_name" in r else r.site
        offsets = {
            "Richards Bay": (-85, 10), "Durban": (10, -16),
            "Cape Recife": (-40, -42), "Bird Island": (14, 16),
            "St Croix": (-62, 26), "Riy Banks": (20, -40),
            "St Francis": (-40, -32), "Fish Hoek": (12, -18),
            "Sea Point": (-30, 28), "Saldanha Bay": (14, 12),
        }
        ax.annotate(f"{label}\n{med:.0f} dB rel.", (lon, lat),
                    textcoords="offset points",
                    xytext=offsets.get(str(label), (8, 6)), fontsize=7,
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="0.4"))
        # Station 13 alternative
        if pd.notna(r.longitude_alternative):
            ax.scatter(r.longitude_alternative, r.latitude_alternative,
                       s=60, facecolors="none", edgecolors="k", linestyles="--", zorder=3)
            ax.annotate("St. 13 alt.\n(unresolved)",
                        (r.longitude_alternative, r.latitude_alternative),
                        textcoords="offset points", xytext=(14, -34), fontsize=7,
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="0.4"))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax))
    cb = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("Median mid-high (100 Hz–8 kHz) level (export dB, relative)")
    ax.set_xlim(15.5, 33.5)
    ax.set_ylim(-35.2, -27.2)
    ax.set_aspect("equal", adjustable="box")
    fig.savefig(FIG / "fig01_station_map_relative_activity.png")
    plt.close(fig)
    log("wrote fig01")

    # ----- Figure 2: coverage by site -----
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    names, n_all, n_qc, n_sent = [], [], [], []
    for s in sites:
        sid = int(s["site"].split("_")[0])
        row = st[st.site.str.extract(r"^(\d+)", expand=False).astype(int) == sid]
        names.append(row.site_name.iloc[0] if len(row) else s["site"])
        n_all.append(s["n"])
        n_qc.append(int(s["qc"].sum()))
        n_sent.append(s["n_sent"])
    y = np.arange(len(names))
    ax.barh(y, n_all, color="0.75", label="all rows")
    ax.barh(y, n_qc, color="C0", label="dur≥55 s, finite mid-high")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("Minute-level records")
    ax.set_title("Coverage of the released South African archive")
    ax.legend(loc="lower right", fontsize=8)
    for i, (a, b, c) in enumerate(zip(n_all, n_qc, n_sent)):
        note = f"n={a:,}"
        if c:
            note += f", sentinel {c:,}"
        ax.text(max(a, b) * 1.01, i, note, va="center", fontsize=7)
    fig.savefig(FIG / "fig02_coverage_by_site.png")
    plt.close(fig)
    log("wrote fig02")

    # ----- Figure 3: hour-of-day relative activity -----
    fig, axes = plt.subplots(2, 5, figsize=(9.5, 5.2), sharex=True)
    for ax, s, name in zip(axes.ravel(), sites, names):
        qc = s["qc"]
        hours = np.arange(24)
        med = np.array([np.nanmedian(s["mh"][qc & (s["hour"] == h)]) for h in hours])
        p25 = np.array([np.nanpercentile(s["mh"][qc & (s["hour"] == h)], 25)
                        if (qc & (s["hour"] == h)).sum() > 20 else np.nan for h in hours])
        p75 = np.array([np.nanpercentile(s["mh"][qc & (s["hour"] == h)], 75)
                        if (qc & (s["hour"] == h)).sum() > 20 else np.nan for h in hours])
        ax.fill_between(hours, p25, p75, color="C0", alpha=0.25, linewidth=0)
        ax.plot(hours, med, color="C0", lw=1.2)
        ax.set_title(name, fontsize=8)
        ax.set_xlim(0, 23)
    for ax in axes[1]:
        ax.set_xlabel("Hour (export clock)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mid-high dB (rel.)")
    fig.suptitle("Diurnal relative mid-high activity (median, IQR). Export clock, timezone unverified.")
    fig.tight_layout()
    fig.savefig(FIG / "fig03_diurnal_relative_activity.png")
    plt.close(fig)
    log("wrote fig03")

    # ----- Figure 4: month heatmap (sites x months, median mh) -----
    # Some sites span short periods; show only months with >= 200 qc minutes
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    months = np.arange(1, 13)
    M = np.full((len(sites), 12), np.nan)
    C = np.zeros((len(sites), 12), dtype=int)
    for i, s in enumerate(sites):
        qc = s["qc"]
        for m in months:
            sel = qc & (s["month"] == m)
            C[i, m - 1] = int(sel.sum())
            if sel.sum() >= 200:
                M[i, m - 1] = np.nanmedian(s["mh"][sel])
    im = ax.imshow(M, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names)
    ax.set_xticks(np.arange(12))
    ax.set_xticklabels(list("JFMAMJJASOND"))
    ax.set_title("Seasonal relative mid-high activity (median export dB). Blank: <200 minutes.")
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.set_label("Median mid-high dB (rel.)")
    fig.tight_layout()
    fig.savefig(FIG / "fig04_seasonal_heatmap.png")
    plt.close(fig)
    log("wrote fig04")

    # ----- Figure 5: typical spectra by site -----
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for s, name in zip(sites, names):
        qc = s["qc"]
        # subsample for speed
        idx = np.where(qc)[0]
        if len(idx) > 20000:
            idx = idx[:: len(idx) // 20000]
        spec = np.nanmedian(s["X"][idx], 0)
        ax.semilogx(CENTRES, spec, label=name, lw=1.1)
    ax.set_xlabel("Band centre (Hz)")
    ax.set_ylabel("Median band level (export dB, relative)")
    ax.set_title("Site-typical third-octave spectra (median of QC minutes)")
    ax.legend(fontsize=6.5, ncol=2, loc="best")
    fig.savefig(FIG / "fig05_typical_spectra_by_site.png")
    plt.close(fig)
    log("wrote fig05")

    # ----- Figure 6: example real windows — quiet vs mid-high transient -----
    # Pick St Croix or Durban for a quiet and a high-contrast 15-min window
    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.6))
    examples = []
    for s, name in zip(sites, names):
        X, dur, rec, t = s["X"], s["dur"], s["rec"], s["t"]
        valid = (dur >= 55) & np.isfinite(X).all(1)
        # find a 15-min consecutive block
        found_quiet = found_loud = False
        n = len(X)
        # stride through a sample
        step = max(1, n // 800)
        best_q, best_l, qv, lv = None, None, np.inf, -np.inf
        i = 0
        while i + 15 <= n:
            if rec[i] == rec[i + 14] and valid[i:i + 15].all():
                dt = np.diff(t[i:i + 15]).astype("timedelta64[s]").astype(np.int64)
                if np.all((dt >= 50) & (dt <= 70)):
                    contrast = np.nanmax(s["mh"][i:i + 15]) - np.nanmedian(s["mh"][i:i + 15])
                    med = np.nanmedian(s["mh"][i:i + 15])
                    if med < qv:
                        qv, best_q = med, (s, name, i)
                    if contrast > lv:
                        lv, best_l = contrast, (s, name, i)
            i += step
        if best_q:
            examples.append(("quieter window",) + best_q)
        if best_l:
            examples.append(("higher mid-high contrast",) + best_l)
        if len(examples) >= 6:
            break
    examples = examples[:6]
    for ax, (tag, s, name, i) in zip(axes.ravel(), examples):
        show = s["X"][i:i + 15].T
        im = ax.imshow(show, origin="lower", aspect="auto", cmap="magma",
                       vmin=np.nanpercentile(show, 5), vmax=np.nanpercentile(show, 99),
                       extent=[-0.5, 14.5, -0.5, 24.5])
        t0 = s["t"].iloc[i]
        ax.set_title(f"{name}: {tag}\n{t0} (export clock)", fontsize=7)
        ax.set_yticks([0, 9, 16, 24])
        ax.set_yticklabels(["31.6", "251", "2k", "7.9k"], fontsize=6)
        ax.set_xticks([0, 7, 14])
    fig.suptitle("Observed 15-minute band patterns on released SA recordings (export dB).")
    fig.tight_layout()
    fig.savefig(FIG / "fig06_example_sa_windows.png")
    plt.close(fig)
    log("wrote fig06")

    # ----- Figure 7: uncertainty / missingness / duration -----
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.3))
    # duration histogram
    durs = np.concatenate([s["dur"] for s in sites])
    axes[0].hist(durs, bins=40, color="C0", range=(0, 120))
    axes[0].axvline(55, color="k", ls="--", lw=0.8)
    axes[0].set_title("Recorded duration (s)")
    axes[0].set_xlabel("dur")
    # fraction of finite bands
    fracs = []
    labels_s = []
    for s, name in zip(sites, names):
        fracs.append(np.isfinite(s["X"]).mean(0))
        labels_s.append(name)
    arr = np.stack(fracs)
    im = axes[1].imshow(arr, aspect="auto", cmap="viridis", vmin=0.7, vmax=1.0)
    axes[1].set_yticks(np.arange(len(names)))
    axes[1].set_yticklabels(names, fontsize=6)
    axes[1].set_xticks([0, 9, 16, 24])
    axes[1].set_xticklabels(["31.6", "251", "2k", "7.9k"], fontsize=6)
    axes[1].set_title("Fraction finite by band")
    fig.colorbar(im, ax=axes[1], fraction=0.05)
    # sentinel + short-duration counts
    axes[2].barh(np.arange(len(names)), [s["n_sent"] for s in sites], color="C3")
    axes[2].set_yticks(np.arange(len(names)))
    axes[2].set_yticklabels(names, fontsize=6)
    axes[2].set_title("Rows with −156.5 dB sentinel")
    axes[2].set_xlabel("count")
    fig.tight_layout()
    fig.savefig(FIG / "fig07_uncertainty_missingness.png")
    plt.close(fig)
    log("wrote fig07")

    # ----- Figure 8: Cape Recife / Riy Banks burst structure -----
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 4.8), sharex=False)
    for ax, key, title in [
        (axes[0], "Cape_Recife", "Cape Recife — 12-minute bursts"),
        (axes[1], "Riy_Banks", "Riy Banks — 12-minute bursts"),
    ]:
        s = next(x for x in sites if key in x["site"])
        # first 3 days of coverage
        t = s["t"]
        t0 = t.min()
        sel = (t >= t0) & (t < t0 + pd.Timedelta(days=3))
        ax.scatter(t[sel], s["mh"][sel], s=4, c=np.where(s["qc"][sel], "C0", "0.7"), alpha=0.8)
        ax.set_ylabel("Mid-high dB (rel.)")
        ax.set_title(title + f"  (from {t0} export clock)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H"))
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig08_burst_structure_cape_riy.png")
    plt.close(fig)
    log("wrote fig08")

    # summary json
    summary = []
    for s, name in zip(sites, names):
        qc = s["qc"]
        summary.append(dict(
            site=name, stem=s["site"], n=int(s["n"]), n_qc=int(qc.sum()),
            n_sentinel=int(s["n_sent"]),
            mh_median=float(np.nanmedian(s["mh"][qc])),
            mh_p10=float(np.nanpercentile(s["mh"][qc], 10)),
            mh_p90=float(np.nanpercentile(s["mh"][qc], 90)),
            t_first=str(s["t"].min()), t_last=str(s["t"].max()),
            n_recorders=int(len(np.unique(s["rec"]))),
        ))
    (FIG / "sa_activity_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log(f"Done. Figures in {FIG}")


if __name__ == "__main__":
    main()
