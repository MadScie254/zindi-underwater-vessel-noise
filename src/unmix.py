#!/usr/bin/env python3
"""Fixed, window-independent linear-energy unmixing and features.

No clip-matching. The same procedure is applied to every 15 x 25 window.
E = 10^(L/10). Background is a per-band interpolant through quieter minutes;
the residual is reconstructed with a mid/high-weighted rank-1 SVD.
"""
from __future__ import annotations

import numpy as np

N_MIN, N_BAND = 15, 25
# Weight mid/high bands more so LF ambient does not dominate the envelope fit.
BAND_WEIGHT = np.ones(N_BAND)
BAND_WEIGHT[:5] = 0.25          # 31.6-79 Hz
BAND_WEIGHT[5:16] = 1.0         # 100 Hz - 1.6 kHz (typical machinery / mid)
BAND_WEIGHT[16:] = 1.15         # >= 2 kHz


def linear_energy(db):
    mask = np.isfinite(db)
    e = np.where(mask, np.power(10.0, db / 10.0), np.nan)
    return e, mask


def interpolate_bg_db(db, mask, ev):
    B = np.full((N_MIN, N_BAND), np.nan)
    for f in range(N_BAND):
        xs = np.where((~ev) & mask[:, f])[0]
        if len(xs) >= 2:
            B[:, f] = np.interp(np.arange(N_MIN), xs, db[xs, f])
        elif len(xs) == 1:
            B[:, f] = db[xs[0], f]
        else:
            finite = db[mask[:, f], f]
            B[:, f] = np.nanpercentile(finite, 20) if len(finite) else np.nan
    return B


def soft_active_minutes(db, mask, band_sl=slice(5, 25)):
    """Active minutes: mid/high energy above a robust baseline. No duration cap."""
    mh = np.array([
        np.nanmean(db[t, band_sl]) if mask[t, band_sl].any() else np.nan
        for t in range(N_MIN)
    ])
    finite = mh[np.isfinite(mh)]
    if len(finite) == 0:
        return np.zeros(N_MIN, dtype=bool), mh, 0.0
    # Robust centre and scale of the quieter half
    q40 = np.percentile(finite, 40)
    quiet = finite[finite <= q40]
    scale = np.std(quiet) if len(quiet) >= 3 else (np.std(finite) + 1e-6)
    scale = max(scale, 1.0)
    # Also a band-count boost criterion (softer than v2's 8 dB x 10 bands)
    Bdb = np.array([
        np.nanmedian(db[mask[:, f], f]) if mask[:, f].any() else np.nan
        for f in range(N_BAND)
    ])
    boost = db - Bdb
    cnt6 = np.array([
        np.sum((boost[t, band_sl] >= 6.0) & mask[t, band_sl]) for t in range(N_MIN)
    ])
    cnt4 = np.array([
        np.sum((boost[t, band_sl] >= 4.0) & mask[t, band_sl]) for t in range(N_MIN)
    ])
    ev = (mh >= (q40 + max(2.5, 1.2 * scale))) | (cnt6 >= 6) | (cnt4 >= 10)
    ev &= np.isfinite(mh)
    return ev, mh, float(np.nanmax(boost[:, band_sl]) if mask[:, band_sl].any() else 0.0)


def rank1_residual(residual, ev, weights=BAND_WEIGHT):
    """Weighted SVD on active minutes; project back onto all 25 bands."""
    rows = ev if ev.any() else np.any(residual > 0, axis=1)
    if not rows.any():
        return np.zeros_like(residual), 0.0, 0.0
    R = residual[rows] * weights[None, :]
    if not np.any(R > 0):
        return np.zeros_like(residual), 0.0, 0.0
    U, S, Vt = np.linalg.svd(R, full_matrices=False)
    tot = max((S ** 2).sum(), 1e-30)
    evr1 = float((S[0] ** 2) / tot)
    evr2 = float((S[1] ** 2) / tot) if len(S) > 1 else 0.0
    recon_w = np.clip(S[0] * U[:, :1] * Vt[:1, :], 0.0, None)
    # undo weights
    recon = recon_w / np.maximum(weights[None, :], 1e-6)
    add = np.zeros_like(residual)
    add[rows] = recon
    return add, evr1, evr2


def extract(db_i):
    """Return a dict of scalar features and the rank-1 share for one window."""
    db_i = np.asarray(db_i, dtype=np.float64)
    e, mask = linear_energy(db_i)
    ev, mh, mh_boost = soft_active_minutes(db_i, mask)
    Bdb = interpolate_bg_db(db_i, mask, ev)
    Be = np.power(10.0, Bdb / 10.0)
    residual = np.nan_to_num(np.clip(e - Be, 0.0, None), nan=0.0)
    residual = np.where(mask, residual, 0.0)
    tot = np.where(mask, np.nan_to_num(e, nan=0.0), 0.0)
    den = float(tot.sum())
    raw_share = float(residual.sum() / den) if den > 0 else 0.0
    add, evr1, evr2 = rank1_residual(residual, ev)
    r1_share = float(np.clip(add.sum() / den, 0.0, 1.0)) if den > 0 else 0.0
    Vmean = add.sum(0) if add.sum() > 0 else residual.mean(0)
    ssum = max(float(Vmean.sum()), 1e-30)
    high_frac = float(Vmean[16:].sum() / ssum)
    mid_frac = float(Vmean[5:16].sum() / ssum)
    low_frac = float(Vmean[:5].sum() / ssum)
    with np.errstate(divide="ignore"):
        Vdb = 10.0 * np.log10(np.maximum(Vmean, 1e-30))
    tilt = float(np.mean(Vdb[16:]) - np.mean(Vdb[:5]))
    mid_tilt = float(np.mean(Vdb[5:16]) - np.mean(Vdb[:5]))
    spec_std = float(np.std(Vdb[Vmean > ssum * 0.005])) if np.any(Vmean > ssum * 0.005) else 0.0
    env = add.sum(1) if add.sum() > 0 else residual.sum(1)
    peak = max(float(env.max()), 1e-30)
    env_n = env / peak
    dur = int((env_n >= 0.25).sum())
    ev_idx = np.where(env_n >= 0.25)[0]
    start = int(ev_idx[0]) if len(ev_idx) else -1
    end = int(ev_idx[-1]) if len(ev_idx) else -1
    miss_m01 = int(not mask[0].all())
    miss_m15 = int(not mask[14].all())
    edge = int(
        (start == 0) or (end == 14) or (miss_m01 and start in (0, 1))
        or (miss_m15 and end in (13, 14))
    )
    if start > 0 and np.isfinite(mh[start]) and np.isfinite(mh[start - 1]):
        jump = float(mh[start] - mh[start - 1])
    else:
        jump = 0.0
    lf_boost = float(np.nanmax((db_i - np.nanmedian(db_i, 0))[:, :5])) if mask[:, :5].any() else 0.0
    if env.sum() > 0:
        p = env / env.sum()
        ent = float(-(p[p > 0] * np.log(p[p > 0] + 1e-30)).sum())
    else:
        ent = 0.0
    n_complete = int(mask.all(1).sum())
    n_ev = int(ev.sum())
    # peakedness: fraction of residual energy in the peak 3 minutes
    top3 = float(np.sort(env)[-3:].sum() / max(env.sum(), 1e-30))
    return dict(
        r1_share=r1_share, raw_share=raw_share, evr1=evr1, evr2=evr2,
        high_frac=high_frac, mid_frac=mid_frac, low_frac=low_frac,
        midhigh_frac=mid_frac + high_frac,
        tilt=tilt, mid_tilt=mid_tilt, spec_std=spec_std,
        jump=jump, dur=float(dur), start=float(start), end=float(end),
        edge=float(edge), n_ev=float(n_ev), n_complete=float(n_complete),
        mh_boost=float(mh_boost), lf_boost=lf_boost, env_entropy=ent,
        top3=top3, miss_m01=float(miss_m01), miss_m15=float(miss_m15),
    )


FEATURE_NAMES = [
    "r1_share", "raw_share", "evr1", "evr2",
    "high_frac", "mid_frac", "low_frac", "midhigh_frac",
    "tilt", "mid_tilt", "spec_std",
    "jump", "dur", "edge", "n_ev", "n_complete",
    "mh_boost", "lf_boost", "env_entropy", "top3",
    "miss_m01", "miss_m15",
]


def feature_vector(feat):
    return np.array([feat[k] for k in FEATURE_NAMES], dtype=np.float64)


def extract_many(db, log_every=0):
    n = len(db)
    X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)
    shares = np.zeros(n)
    for i in range(n):
        f = extract(db[i])
        X[i] = feature_vector(f)
        shares[i] = f["r1_share"]
        if log_every and i and i % log_every == 0:
            print(f"  unmix {i}/{n}", flush=True)
    return X, shares
