#!/usr/bin/env python3
"""v7 synthetic passage mixer (physics-family methods, no external data).

Declared physics-family methods used here (all parameters drawn from fixed,
hand-set priors; nothing is fitted to Test.csv or to public scores):
  * Time-varying closest-point-of-approach (CPA) geometry:
      r(t) = sqrt(r_cpa^2 + (v * (t - t_cpa))^2), integrated per minute
      (6 sub-samples). r_cpa ~ logU(150 m, 6 km), v ~ U(1.5, 10) m/s,
      t_cpa ~ U(-8, 22) min relative to a 15-min window (passages may only
      clip the window).
  * Transmission loss: geometric spreading k*log10(r), k ~ U(10, 20)
    (cylindrical..spherical), plus Thorp (1967) band absorption alpha(f) dB/km.
  * Optional Lloyd-mirror (surface-image dipole) low-frequency loss,
      soft form x^2/(1+x^2), x = 4*pi*f*z_s*z_r/(c*r), z_s ~ U(2, 8) m,
      z_r ~ U(8, 40) m, c = 1500 m/s.
  * Relative acoustic channel: smooth random 2nd-order polynomial in log f
    (+/-~3 dB per term) and optional high-pass roll-off.
  * Time-trajectory variation of VTUAD clips: linear-in-dB time warping to a
    random duration (2..20 min), optional time reversal, random placement.
  * Physics-family source spectra (ship-like): broadband machinery/propeller
    spectrum peaking 40-200 Hz with -15..-25 dB/decade fall-off, 0-4 tonal
    lines (narrow TOL boosts below 1 kHz), optional cavitation hump 1-5 kHz;
    plus the v3/v4 'mid/flat/hf/broad' shapes for continuity.
  * Target added-energy share prior: 70% Beta(1.6,2.8), 15% logU(0.005,0.1),
    15% Beta(3,1.5); 12% of additions carry a second passage (same source fold).
Label = linear-energy share of added energy over observed cells (as v3-v6).
"""
from __future__ import annotations

import numpy as np

CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))
LOGF = np.linspace(-1, 1, 25)
C_SOUND = 1500.0


def thorp_db_per_km(f_hz):
    f = np.asarray(f_hz) / 1000.0
    f2 = f * f
    return 0.11 * f2 / (1 + f2) + 44 * f2 / (4100 + f2) + 2.75e-4 * f2 + 0.003


ALPHA = thorp_db_per_km(CENTRES)


def ship_spectrum(rng):
    """Ship-like source spectral shape (linear energy, sums to 1)."""
    kind = rng.choice(["ship", "ship", "ship", "mid", "flat", "hf", "broad"])
    idx = np.arange(25)
    if kind == "ship":
        fpk = rng.uniform(40, 200)
        slope = rng.uniform(15, 25)
        L = -slope * np.abs(np.log10(CENTRES / fpk))
        L[CENTRES < fpk] = -rng.uniform(3, 12) * np.abs(np.log10(CENTRES[CENTRES < fpk] / fpk)) * 2
        for _ in range(int(rng.integers(0, 5))):
            b = int(rng.integers(0, 15))
            L[b] += rng.uniform(3, 12)
        if rng.random() < 0.4:
            mu = rng.uniform(np.log10(1000), np.log10(5000))
            L += rng.uniform(3, 12) * np.exp(-0.5 * ((np.log10(CENTRES) - mu) / 0.15) ** 2)
    elif kind == "mid":
        L = 10 * np.log10(np.exp(-0.5 * ((idx - rng.uniform(8, 14)) / rng.uniform(2, 5)) ** 2) + 1e-6)
    elif kind == "flat":
        L = rng.normal(0, 1.5, 25)
    elif kind == "hf":
        L = rng.uniform(2, 8) * LOGF
    else:
        L = 10 * np.log10(np.exp(-0.5 * ((idx - rng.uniform(10, 18)) / rng.uniform(4, 8)) ** 2) + 1e-6)
        L += rng.uniform(-2, 4) * LOGF
    S = 10 ** (L / 10)
    return S / S.sum(), "phys_" + kind


def physics_bank(rng, n):
    return [(ship_spectrum(rng)) for _ in range(n)]


def channel_db(rng):
    a1, a2 = rng.normal(0, 3.0), rng.normal(0, 2.0)
    L = a1 * LOGF + a2 * (LOGF ** 2 - 1 / 3)
    if rng.random() < 0.3:  # high-pass roll-off
        fc = 10 ** rng.uniform(np.log10(40), np.log10(250))
        order = rng.uniform(6, 18)
        L += -order * np.clip(np.log2(fc / CENTRES), 0, None)
    return L


def cpa_tl_db(rng, n_min=15, lloyd=None):
    """Per-minute, per-band relative received level (dB) for one CPA passage.
    Returns (15,25) dB (relative), and the minute-range array."""
    r_cpa = 10 ** rng.uniform(np.log10(150), np.log10(6000))
    v = rng.uniform(1.5, 10.0) * 60.0              # m / min
    t_cpa = rng.uniform(-8, 22)
    k = rng.uniform(10, 20)
    sub = (np.arange(n_min)[:, None] + (np.arange(6)[None, :] + 0.5) / 6.0).ravel()
    r = np.sqrt(r_cpa ** 2 + (v * (sub - t_cpa)) ** 2)
    TL = k * np.log10(r)[:, None] + ALPHA[None, :] * r[:, None] / 1000.0
    if lloyd is None:
        lloyd = rng.random() < 0.5
    if lloyd:
        zs, zr = rng.uniform(2, 8), rng.uniform(8, 40)
        x = 4 * np.pi * CENTRES[None, :] * zs * zr / (C_SOUND * r[:, None])
        TL += -10 * np.log10(x ** 2 / (1 + x ** 2) + 1e-12)
    I = 10 ** (-TL / 10)
    I = I.reshape(n_min, 6, 25).mean(1)
    return I / I.max()


def warp_clip(rng, V):
    """Time-warp a (n,25) clip to a random duration and place it on 15 min."""
    n = V.shape[0]
    D = int(np.clip(np.round(10 ** rng.uniform(np.log10(2), np.log10(20))), 2, 20))
    Ldb = 10 * np.log10(V)
    if rng.random() < 0.5:
        Ldb = Ldb[::-1]
    if n == 1:
        W = np.repeat(Ldb, D, 0)
    else:
        src_t = np.linspace(0, 1, n)
        dst_t = np.linspace(0, 1, D)
        W = np.stack([np.interp(dst_t, src_t, Ldb[:, b]) for b in range(25)], 1)
    W = W + rng.normal(0, 0.7, (D, 1)) + rng.normal(0, 0.5, W.shape)
    out = np.zeros((15, 25))
    start = int(rng.integers(-D + 1, 15))
    for i in range(D):
        t = start + i
        if 0 <= t < 15:
            out[t] = 10 ** (W[i] / 10)
    return out


def place_old(rng, V):
    """v3/v4 placement (crop / shift / pad) for continuity."""
    vlen = V.shape[0]
    if vlen >= 15:
        s = int(rng.integers(0, vlen - 14)) if vlen > 15 else 0
        Vw = V[s:s + 15].copy()
    else:
        Vw = np.zeros((15, 25))
        start = int(rng.integers(-vlen + 1, 15))
        for k in range(vlen):
            if 0 <= start + k < 15:
                Vw[start + k] = V[k]
    return Vw


def passage(rng, src):
    """src = ('clip', (n,25) energy) or ('phys', (25,) spectrum). Returns (15,25) linear."""
    kind, V = src
    if kind == "phys":
        I = cpa_tl_db(rng)
        flick = 10 ** (rng.normal(0, 0.8, (15, 1)) / 10)
        P = I * V[None, :] * flick
    else:
        u = rng.random()
        if u < 0.40:            # organiser-like: warped trajectory
            P = warp_clip(rng, V)
        elif u < 0.75:          # clip spectrum x physical CPA trajectory
            I = cpa_tl_db(rng)
            if rng.random() < 0.5:
                spec = V.mean(0)
                P = I * spec[None, :] * 10 ** (rng.normal(0, 0.8, (15, 1)) / 10)
            else:  # keep clip texture: warped clip to full 15 min x CPA
                n = V.shape[0]
                Ldb = 10 * np.log10(V)
                W = np.stack([np.interp(np.linspace(0, 1, 15), np.linspace(0, 1, n), Ldb[:, b])
                              for b in range(25)], 1) if n > 1 else np.repeat(Ldb, 15, 0)
                P = I * 10 ** (W / 10)
        else:                   # legacy placement
            P = place_old(rng, V)
    return P * 10 ** (channel_db(rng) / 10)[None, :]


def sample_share(rng):
    u = rng.random()
    if u < 0.70:
        s = rng.beta(1.6, 2.8)
    elif u < 0.85:
        s = 10 ** rng.uniform(np.log10(0.005), np.log10(0.1))
    else:
        s = rng.beta(3.0, 1.5)
    return float(np.clip(s, 0.005, 0.95))


def mix_one_v7(bg, srcs, rng, p_zero=0.62):
    """bg: (15,25) dB; srcs: list of 1-2 source tuples. Returns db, share, flag."""
    bg = bg.astype(np.float64).copy()
    if rng.random() < 0.42 and np.isfinite(bg[0]).all():
        bg[0] = np.nan
    if rng.random() < 0.067 and np.isfinite(bg[-1]).all():
        bg[-1] = np.nan
    mask = np.isfinite(bg)
    e_bg = np.where(mask, 10 ** (bg / 10.0), np.nan)
    e0 = np.nan_to_num(e_bg, nan=0.0)
    add = np.zeros((15, 25))
    added = False
    if rng.random() >= p_zero:
        s_tgt = sample_share(rng)
        bg_sum = e0[mask].sum()
        parts = []
        for j, src in enumerate(srcs):
            P = passage(rng, src)
            if P[mask].sum() > 0:
                w = 1.0 if j == 0 else 10 ** (rng.uniform(-10, 3) / 10)
                parts.append(w * P / P[mask].sum())
        if parts:
            Psum = np.sum(parts, 0)
            g = (s_tgt / (1 - s_tgt)) * bg_sum / max(Psum[mask].sum(), 1e-30)
            add = np.where(mask, g * Psum, 0.0)
            added = True
    mix = np.where(mask, e0 + add, np.nan)
    good = np.isfinite(mix) & (mix > 0)
    db = np.full((15, 25), np.nan)
    db[good] = np.round(10.0 * np.log10(mix[good]), 1)
    if added:
        obs = np.isfinite(db)
        share = float(np.clip(np.where(obs, add, 0).sum() / max(np.where(obs, mix, 0).sum(), 1e-30), 0, 1))
        return db, share, int(share > 0)
    return db, 0.0, 0
