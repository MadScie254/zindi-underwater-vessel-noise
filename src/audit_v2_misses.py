#!/usr/bin/env python3
"""Audit v2 zeros and compare continuous unmixing features: Test vs SA."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import train_v2 as t

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "v3_audit"
OUT.mkdir(parents=True, exist_ok=True)
CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))
SEED = 42


def log(msg):
    print(msg, flush=True)


def interpolate_bg_db(db_i, mask_i, ev=None):
    """Per-band dB interpolation through event minutes; extrapolate missing edges."""
    Btf = np.full((15, 25), np.nan)
    if ev is None:
        ev = np.zeros(15, dtype=bool)
    for f in range(25):
        xs = np.where((~ev) & mask_i[:, f])[0]
        if len(xs) >= 2:
            Btf[:, f] = np.interp(np.arange(15), xs, db_i[xs, f])
        elif len(xs) == 1:
            Btf[:, f] = db_i[xs[0], f]
        else:
            finite = db_i[mask_i[:, f], f]
            Btf[:, f] = np.nanmedian(finite) if len(finite) else np.nan
    return Btf


def soft_event_mask(db_i, mask_i, thr=3.0, min_bands=4, band_sl=slice(5, 25)):
    Bdb = np.array([
        np.nanmedian(db_i[mask_i[:, f], f]) if mask_i[:, f].any() else np.nan
        for f in range(25)
    ])
    boost = db_i - Bdb
    cnt = np.array([
        np.sum((boost[tt, band_sl] >= thr) & mask_i[tt, band_sl]) for tt in range(15)
    ])
    ev = cnt >= min_bands
    return ev, Bdb, boost, cnt


def evr_of(R):
    if R.size == 0 or not np.any(R > 0):
        return 0.0, 0.0
    _, S, _ = np.linalg.svd(R, full_matrices=False)
    tot = max((S ** 2).sum(), 1e-30)
    evr1 = float((S[0] ** 2) / tot)
    evr2 = float((S[1] ** 2) / tot) if len(S) > 1 else 0.0
    return evr1, evr2


def unmix_window(db_i, ev=None, thr=3.0, min_bands=4):
    """Continuous interpolated-bg + rank-1 residual unmixing. No official-like hard gate."""
    mask_i = np.isfinite(db_i)
    e_i = np.where(mask_i, 10 ** (db_i / 10.0), np.nan)
    if ev is None:
        ev, Bdb, boost, cnt = soft_event_mask(db_i, mask_i, thr, min_bands)
    else:
        Bdb = np.array([
            np.nanmedian(db_i[mask_i[:, f], f]) if mask_i[:, f].any() else np.nan
            for f in range(25)
        ])
        boost = db_i - Bdb
        cnt = np.array([
            np.sum((boost[tt, 5:] >= thr) & mask_i[tt, 5:]) for tt in range(15)
        ])
    Btf = interpolate_bg_db(db_i, mask_i, ev if ev.any() else None)
    Be = 10 ** (Btf / 10.0)
    residual = np.nan_to_num(np.clip(e_i - Be, 0.0, None), nan=0.0)
    residual = np.where(mask_i, residual, 0.0)
    tot = np.where(mask_i, np.nan_to_num(e_i, nan=0.0), 0.0)
    den = tot.sum()
    raw_share = float(residual.sum() / den) if den > 0 else 0.0
    # rank-1 on event minutes if any, else on all minutes with residual
    rows = ev if ev.any() else np.any(residual > 0, 1)
    R = residual[rows]
    evr1, evr2 = evr_of(R) if ev.any() or np.any(R) else evr_of(residual)
    if ev.any() and np.any(R > 0) and ev.sum() >= 1:
        if ev.sum() >= 2:
            U, S, Vt = np.linalg.svd(R, full_matrices=False)
            Vhat = np.clip(S[0] * U[:, :1] * Vt[:1, :], 0.0, None)
        else:
            Vhat = R
        add = np.zeros_like(residual)
        add[rows] = Vhat
        r1_share = float(add.sum() / den) if den > 0 else 0.0
        Vmean = Vhat.mean(0) if Vhat.ndim == 2 else Vhat
    else:
        r1_share = 0.0
        Vmean = residual.mean(0)
        add = residual
    ssum = max(Vmean.sum(), 1e-30)
    high_frac = float(Vmean[16:].sum() / ssum)
    mid_frac = float(Vmean[5:16].sum() / ssum)
    low_frac = float(Vmean[:5].sum() / ssum)
    with np.errstate(divide="ignore"):
        Vdb = 10 * np.log10(np.maximum(Vmean, 1e-30))
    tilt = float(np.mean(Vdb[16:]) - np.mean(Vdb[:5]))
    mid_tilt = float(np.mean(Vdb[5:16]) - np.mean(Vdb[:5]))
    # temporal envelope from mid-high dB or residual energy
    env = residual.sum(1)
    env_n = env / max(env.max(), 1e-30)
    # duration at 25% of peak
    dur = int((env_n >= 0.25).sum())
    # onset: first minute env_n>=0.25
    ev_idx = np.where(env_n >= 0.25)[0]
    start = int(ev_idx[0]) if len(ev_idx) else -1
    end = int(ev_idx[-1]) if len(ev_idx) else -1
    edge = bool(start == 0 or end == 14 or (start >= 0 and not np.isfinite(db_i[max(start-1, 0)]).all() and start <= 1) or (end == 14 or (end >= 0 and end >= 13 and not np.isfinite(db_i[min(end+1, 14)]).all())))
    mh = np.nanmean(db_i[:, 5:], 1)
    if start > 0 and np.isfinite(mh[start]) and np.isfinite(mh[start - 1]):
        jump = float(mh[start] - mh[start - 1])
    else:
        jump = 0.0
    # max mid-high boost
    mh_boost = np.nanmax(boost[:, 5:]) if mask_i[:, 5:].any() else 0.0
    lf_boost = np.nanmax(boost[:, :5]) if mask_i[:, :5].any() else 0.0
    # spectral flatness of residual (dB std)
    spec_std = float(np.std(Vdb[Vmean > 0])) if np.any(Vmean > 0) else 0.0
    # peakedness of envelope
    if env.sum() > 0:
        p = env / env.sum()
        ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    else:
        ent = 0.0
    n_complete = int(mask_i.all(1).sum())
    miss_m01 = not mask_i[0].all()
    miss_m15 = not mask_i[14].all()
    return dict(
        raw_share=raw_share, r1_share=r1_share, evr1=evr1, evr2=evr2,
        high_frac=high_frac, mid_frac=mid_frac, low_frac=low_frac,
        tilt=tilt, mid_tilt=mid_tilt, jump=jump, dur=dur,
        start=start, end=end, edge=int(edge),
        n_ev_soft=int(ev.sum()), n_ev_cnt=cnt,
        mh_boost=float(mh_boost), lf_boost=float(lf_boost),
        spec_std=spec_std, env_entropy=ent, env=env_n,
        Vmean=Vmean, n_complete=n_complete,
        miss_m01=int(miss_m01), miss_m15=int(miss_m15),
        ev=ev, residual_sum=float(residual.sum()),
    )


def plot_window(db_i, title, path, ev=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
    show = db_i.copy()
    vmin, vmax = np.nanpercentile(show, 5), np.nanpercentile(show, 99)
    im = axes[0].imshow(show.T, origin="lower", aspect="auto", cmap="magma",
                        vmin=vmin, vmax=vmax, extent=[-0.5, 14.5, -0.5, 24.5])
    axes[0].set_yticks([0, 4, 9, 16, 24])
    axes[0].set_yticklabels(["31.6", "79.4", "251", "1995", "7943"])
    axes[0].set_xlabel("minute")
    axes[0].set_ylabel("band (Hz)")
    if ev is not None and ev.any():
        for tt in np.where(ev)[0]:
            axes[0].axvline(tt, color="cyan", alpha=0.35, lw=6)
    fig.colorbar(im, ax=axes[0], label="dB")
    # mean spectrum loud vs quiet
    mask = np.isfinite(db_i)
    e = np.where(mask, 10 ** (db_i / 10), np.nan)
    med = np.nanmedian(e, 0)
    loud = ev if ev is not None and ev.any() else (np.nansum(e, 1) >= np.nanmedian(np.nansum(e, 1)))
    loud_sp = np.nanmean(db_i[loud], 0) if loud.any() else np.nanmean(db_i, 0)
    quiet = ~loud
    quiet_sp = np.nanmean(db_i[quiet], 0) if quiet.any() else np.nanmean(db_i, 0)
    axes[1].semilogx(CENTRES, quiet_sp, label="quiet dB", color="0.4")
    axes[1].semilogx(CENTRES, loud_sp, label="loud dB", color="C3")
    axes[1].set_xlabel("Hz")
    axes[1].set_ylabel("dB")
    axes[1].legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ids, db_te, sample = t.load_test()
    log("Predicting v2 on Test...")
    sh, sc, fl, fps = t.predict(db_te)
    v2 = pd.read_csv(ROOT / "submissions" / "sub_v2.csv", dtype={"ID": str})
    assert np.allclose(v2.share_added_vessel.to_numpy(), sh, equal_nan=True)
    zix = np.where(fl == 0)[0]
    pix = np.where(fl == 1)[0]
    log(f"v2 zeros={len(zix)}  detections={len(pix)}")

    log("Loading SA windows...")
    sa = t.load_sa_windows(cap_per_file=300, stride=30)
    log(f"SA windows: {len(sa)}")

    # unmix all test + SA with a soft 3dB mask (for characterization)
    log("Continuous unmixing on Test and SA...")
    feats_te, feats_sa = [], []
    for i in range(len(db_te)):
        u = unmix_window(db_te[i])
        u["i"] = i
        u["v2_share"] = float(sh[i])
        u["v2_flag"] = int(fl[i])
        u["v2_score"] = float(sc[i])
        # also record why v2 rejected
        ev8, Bdb, boost, cnt8 = t._event_mask(db_te[i], np.isfinite(db_te[i]), 8.0, 10)
        reason = "detected"
        if fl[i] == 0:
            if ev8.sum() < 1:
                reason = "no_8dB_event"
            else:
                fp = t._fingerprint(db_te[i], np.where(np.isfinite(db_te[i]), 10 ** (db_te[i] / 10), np.nan),
                                    np.isfinite(db_te[i]), ev8, Bdb)
                fails = []
                if fp["high_frac"] < 0.15:
                    fails.append("hf")
                if fp["tilt"] < 2.0:
                    fails.append("tilt")
                if fp["evr1"] < 0.7:
                    fails.append("evr")
                if not (fp["jump"] >= 6.0 or fp["n_ev"] >= 2):
                    fails.append("jump")
                reason = "+".join(fails) if fails else "other"
                u["v2_hf"] = fp["high_frac"]
                u["v2_tilt"] = fp["tilt"]
                u["v2_jump"] = fp["jump"]
                u["v2_evr"] = fp["evr1"]
                u["v2_nev"] = fp["n_ev"]
        u["fail_reason"] = reason
        u["n_ev_8dB"] = int(ev8.sum())
        feats_te.append(u)
        if i % 300 == 0:
            log(f"  test {i}")
    for i in range(len(sa)):
        u = unmix_window(sa[i])
        u["i"] = i
        feats_sa.append(u)

    # fail-reason counts
    reasons = pd.Series([u["fail_reason"] for u in feats_te])
    log("\n=== v2 fail / status counts ===")
    log(reasons.value_counts().to_string())

    # characterise zeros by soft unmix
    zeros = [u for u in feats_te if u["v2_flag"] == 0]
    dets = [u for u in feats_te if u["v2_flag"] == 1]

    def summarize(rows, name):
        arr = lambda k: np.array([r[k] for r in rows], dtype=float)
        log(f"\n{name} n={len(rows)}")
        for k in ["r1_share", "raw_share", "high_frac", "mid_frac", "low_frac", "tilt",
                  "jump", "dur", "evr1", "evr2", "mh_boost", "lf_boost", "n_ev_soft", "spec_std"]:
            a = arr(k)
            log(f"  {k:12s} mean={a.mean():7.3f}  p10={np.percentile(a,10):7.3f}  "
                f"med={np.median(a):7.3f}  p90={np.percentile(a,90):7.3f}")
        log(f"  edge fraction {arr('edge').mean():.3f}  miss_m01 {arr('miss_m01').mean():.3f}  "
            f"miss_m15 {arr('miss_m15').mean():.3f}")
        log(f"  dur>=7 { (arr('dur')>=7).mean():.3f}  dur>=10 {(arr('dur')>=10).mean():.3f}  "
            f"start==0 {(arr('start')==0).mean():.3f}  end==14 {(arr('end')==14).mean():.3f}")
        log(f"  mh_boost in [2,8) {( (arr('mh_boost')>=2)&(arr('mh_boost')<8) ).mean():.3f}  "
            f"mh_boost>=8 {(arr('mh_boost')>=8).mean():.3f}")
        log(f"  low_frac>=0.5 & r1_share>=0.05 {((arr('low_frac')>=0.5)&(arr('r1_share')>=0.05)).mean():.3f}")
        log(f"  mid_frac>=0.4 & high_frac<0.15 & r1>=0.05 {((arr('mid_frac')>=0.4)&(arr('high_frac')<0.15)&(arr('r1_share')>=0.05)).mean():.3f}")

    summarize(dets, "V2 DETECTIONS")
    summarize(zeros, "V2 ZEROS")
    summarize(feats_sa, "NATURAL SA")

    # How many zeros look official-like under looser criteria?
    def count_gate(rows, hf=0.10, tilt=0.0, jump=4.0, evr=0.6, mh=5.0, min_ev=1):
        n = 0
        for r in rows:
            if (r["n_ev_soft"] >= min_ev and r["high_frac"] >= hf and r["tilt"] >= tilt
                    and r["evr1"] >= evr and (r["jump"] >= jump or r["n_ev_soft"] >= 2)
                    and r["mh_boost"] >= mh):
                n += 1
        return n

    log("\n=== zeros that would pass looser official-like gates (soft 3dB mask features) ===")
    for cfg in [
        dict(hf=0.15, tilt=2, jump=6, evr=0.7, mh=8),
        dict(hf=0.10, tilt=0, jump=4, evr=0.6, mh=6),
        dict(hf=0.08, tilt=-5, jump=3, evr=0.6, mh=5),
        dict(hf=0.05, tilt=-10, jump=2, evr=0.5, mh=4),
        dict(hf=0.0, tilt=-20, jump=0, evr=0.5, mh=3),
    ]:
        n_z = count_gate(zeros, **cfg)
        n_sa = count_gate(feats_sa, **cfg)
        n_d = count_gate(dets, **cfg)
        log(f"  {cfg}  zeros_pass={n_z}/{len(zeros)} ({n_z/len(zeros):.3f})  "
            f"SA={n_sa}/{len(feats_sa)} ({n_sa/len(feats_sa):.3f})  dets={n_d}/{len(dets)}")

    # TEST vs SA separation of a continuous 'official score'
    def off_score(r):
        return float(np.clip(
            0.30 * np.clip(r["high_frac"] / 0.30, 0, 1)
            + 0.20 * np.clip((r["tilt"] + 10) / 30.0, 0, 1)
            + 0.15 * np.clip(r["jump"] / 15.0, 0, 1)
            + 0.15 * np.clip((r["evr1"] - 0.5) / 0.5, 0, 1)
            + 0.10 * np.clip(r["mh_boost"] / 15.0, 0, 1)
            + 0.10 * np.clip(r["mid_frac"] / 0.5, 0, 1),
            0, 1,
        ))

    for r in feats_te:
        r["off_score"] = off_score(r)
    for r in feats_sa:
        r["off_score"] = off_score(r)
    te_s = np.array([r["off_score"] for r in feats_te])
    sa_s = np.array([r["off_score"] for r in feats_sa])
    z_s = np.array([r["off_score"] for r in zeros])
    d_s = np.array([r["off_score"] for r in dets])
    log("\n=== continuous official-score ===")
    log(f"  TEST all  mean={te_s.mean():.3f} p50={np.median(te_s):.3f} p90={np.percentile(te_s,90):.3f}")
    log(f"  TEST dets mean={d_s.mean():.3f} p50={np.median(d_s):.3f}")
    log(f"  TEST zeros mean={z_s.mean():.3f} p50={np.median(z_s):.3f} p90={np.percentile(z_s,90):.3f}")
    log(f"  SA        mean={sa_s.mean():.3f} p50={np.median(sa_s):.3f} p90={np.percentile(sa_s,90):.3f}")
    # how many zeros score above SA p99 / p95
    sa_p95, sa_p99 = np.percentile(sa_s, 95), np.percentile(sa_s, 99)
    log(f"  zeros > SA p95 ({sa_p95:.3f}): {(z_s>sa_p95).sum()}  > SA p99 ({sa_p99:.3f}): {(z_s>sa_p99).sum()}")
    log(f"  all TEST > SA p95: {(te_s>sa_p95).sum()}  > SA p99: {(te_s>sa_p99).sum()}")

    # duration / LF / subtle breakdown of zeros
    z_dur7 = [r for r in zeros if r["dur"] >= 7 and r["r1_share"] >= 0.05]
    z_lf = [r for r in zeros if r["low_frac"] >= 0.50 and r["r1_share"] >= 0.05]
    z_subtle = [r for r in zeros if 2 <= r["mh_boost"] < 8 and r["r1_share"] >= 0.02]
    z_edge = [r for r in zeros if r["edge"] and r["r1_share"] >= 0.05]
    z_mid = [r for r in zeros if r["mid_frac"] >= 0.4 and r["high_frac"] < 0.15 and r["r1_share"] >= 0.05]
    z_hf_near = [r for r in zeros if r["high_frac"] >= 0.10 and r["r1_share"] >= 0.05]
    log("\n=== zero subsets (r1_share threshold applied) ===")
    log(f"  long dur>=7: {len(z_dur7)}  LF-dominated: {len(z_lf)}  subtle 2-8dB: {len(z_subtle)}")
    log(f"  edge-clipped: {len(z_edge)}  mid-freq not HF: {len(z_mid)}  near-HF hf>=0.10: {len(z_hf_near)}")

    # Plot grids
    def grid(rows, name, k=16):
        rows = sorted(rows, key=lambda r: -r["r1_share"])[:k]
        if not rows:
            return
        ncols = 4
        nrows = int(np.ceil(len(rows) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.2 * nrows))
        axes = np.atleast_2d(axes)
        for ax, r in zip(axes.ravel(), rows):
            show = db_te[r["i"]].T
            ax.imshow(show, origin="lower", aspect="auto", cmap="magma",
                      vmin=np.nanpercentile(show, 5), vmax=np.nanpercentile(show, 99))
            ax.set_title(
                f"i={r['i']} r1={r['r1_share']:.2f} hf={r['high_frac']:.2f}\n"
                f"dur={r['dur']} tilt={r['tilt']:.0f} mh={r['mh_boost']:.1f} {r['fail_reason']}",
                fontsize=7,
            )
            ax.set_xticks([])
            ax.set_yticks([])
        for ax in axes.ravel()[len(rows):]:
            ax.axis("off")
        fig.suptitle(name)
        fig.tight_layout()
        fig.savefig(OUT / f"{name}.png", dpi=110)
        plt.close(fig)
        log(f"  wrote {name}.png  n={len(rows)}")

    grid(dets, "grid_v2_detections")
    grid(z_hf_near, "grid_zeros_near_HF")
    grid(z_lf, "grid_zeros_LF")
    grid(z_subtle, "grid_zeros_subtle")
    grid(z_dur7, "grid_zeros_long")
    grid(z_edge, "grid_zeros_edge")
    grid(z_mid, "grid_zeros_midfreq")

    # individual detailed plots: 8 detections, 8 near-HF zeros, 4 LF, 4 long, 4 subtle, 4 random zeros
    rng = np.random.default_rng(SEED)
    def pick(rows, n, key="r1_share"):
        rows = sorted(rows, key=lambda r: -r[key])
        return rows[:n]

    cases = []
    cases += [("det", r) for r in pick(dets, 8)]
    cases += [("zero_hf", r) for r in pick(z_hf_near, 8)]
    cases += [("zero_lf", r) for r in pick(z_lf, 4)]
    cases += [("zero_long", r) for r in pick(z_dur7, 4)]
    cases += [("zero_subtle", r) for r in pick(z_subtle, 4)]
    if zeros:
        rand = list(rng.choice(len(zeros), size=min(4, len(zeros)), replace=False))
        cases += [("zero_rand", zeros[j]) for j in rand]

    for tag, r in cases:
        title = (f"{tag} i={r['i']} v2={r['v2_share']:.3f} r1={r['r1_share']:.3f} "
                 f"hf={r['high_frac']:.2f} mid={r['mid_frac']:.2f} low={r['low_frac']:.2f} "
                 f"dur={r['dur']} tilt={r['tilt']:.1f} mh={r['mh_boost']:.1f} {r['fail_reason']}")
        plot_window(db_te[r["i"]], title, OUT / f"win_{tag}_{r['i']}.png", ev=r["ev"])

    # Feature histograms TEST dets / zeros / SA
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, k in zip(axes.ravel(),
                     ["r1_share", "high_frac", "tilt", "mh_boost", "dur", "off_score"]):
        ax.hist([r[k] for r in dets], bins=30, alpha=0.6, density=True, label="v2 det", color="C3")
        ax.hist([r[k] for r in zeros], bins=30, alpha=0.5, density=True, label="v2 zero", color="C0")
        ax.hist([r[k] for r in feats_sa], bins=30, alpha=0.4, density=True, label="SA", color="0.4")
        ax.set_title(k)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "feature_hists_test_vs_sa.png", dpi=120)
    plt.close(fig)

    # EVR1 vs high_frac scatter
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter([r["high_frac"] for r in feats_sa], [r["evr1"] for r in feats_sa],
               s=8, alpha=0.25, c="0.5", label="SA")
    ax.scatter([r["high_frac"] for r in zeros], [r["evr1"] for r in zeros],
               s=10, alpha=0.4, c="C0", label="v2 zero")
    ax.scatter([r["high_frac"] for r in dets], [r["evr1"] for r in dets],
               s=12, alpha=0.6, c="C3", label="v2 det")
    ax.set_xlabel("high_frac"); ax.set_ylabel("EVR1"); ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "scatter_hf_evr1.png", dpi=120)
    plt.close(fig)

    # Save compact table (no arrays)
    drop = {"Vmean", "env", "ev", "n_ev_cnt", "residual_sum"}
    rows = [{k: v for k, v in u.items() if k not in drop} for u in feats_te]
    pd.DataFrame(rows).to_csv(OUT / "test_unmix_features.csv", index=False)

    payload = dict(
        n_zeros=len(zeros),
        n_dets=len(dets),
        fail_reasons=reasons.value_counts().to_dict(),
        zeros_long=len(z_dur7),
        zeros_lf=len(z_lf),
        zeros_subtle=len(z_subtle),
        zeros_edge=len(z_edge),
        zeros_mid=len(z_mid),
        zeros_hf_near=len(z_hf_near),
        official_score=dict(
            test_mean=float(te_s.mean()),
            zeros_mean=float(z_s.mean()),
            dets_mean=float(d_s.mean()),
            sa_mean=float(sa_s.mean()),
            zeros_above_sa_p95=int((z_s > sa_p95).sum()),
            zeros_above_sa_p99=int((z_s > sa_p99).sum()),
        ),
    )
    (OUT / "audit_summary.json").write_text(json.dumps(payload, indent=2, default=str))
    log(f"\nWrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
