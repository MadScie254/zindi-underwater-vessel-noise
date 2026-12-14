#!/usr/bin/env python3
"""Extra per-window features for v7 (each window processed independently;
no cross-window, SA-clip or Test-set information)."""
import numpy as np

GROUPS = [slice(0, 5), slice(5, 10), slice(10, 15), slice(15, 20), slice(20, 25)]
EXTRA_NAMES = (["tot_range", "tot_std", "tot_p90_p10", "tot_ac1", "tot_peak_pos", "tot_curv"]
               + [f"g{i}_{s}" for i in range(5) for s in ("range", "excess_min", "excess_q25")]
               + ["excess_q25_all", "excess_min_all", "excess_q40_all", "slope_mean", "slope_peak_minus_quiet",
                  "corr_lo_hi", "n_missing_min"])


def extra(db):
    db = np.asarray(db, float)
    m = np.isfinite(db)
    rows = m.all(1)
    e = np.where(m, 10 ** (db / 10), np.nan)
    D = db[rows]; E = e[rows]
    out = np.zeros(len(EXTRA_NAMES))
    if len(D) < 3:
        return out
    tot = 10 * np.log10(E.sum(1))
    o = [np.ptp(tot), tot.std(), np.percentile(tot, 90) - np.percentile(tot, 10)]
    tc = tot - tot.mean()
    o.append(float((tc[1:] * tc[:-1]).sum() / max((tc ** 2).sum(), 1e-9)))
    o.append(float(np.argmax(tot) / max(len(tot) - 1, 1)))
    # curvature: quadratic fit coefficient (rise-and-fall => negative)
    tt = np.linspace(-1, 1, len(tot))
    o.append(float(np.polyfit(tt, tot, 2)[0]))
    for g in GROUPS:
        Eg = E[:, g].sum(1)
        Lg = 10 * np.log10(Eg)
        o.append(np.ptp(Lg))
        o.append(float((Eg - Eg.min()).sum() / Eg.sum()))
        q = np.percentile(Eg, 25)
        o.append(float(np.clip(Eg - q, 0, None).sum() / Eg.sum()))
    for qq in (25, 0, 40):
        B = np.percentile(E, qq, axis=0)
        o_val = float(np.clip(E - B[None, :], 0, None).sum() / E.sum())
        o.append(o_val)
    # reorder to match names: excess_q25_all, excess_min_all, excess_q40_all
    lf = np.log10(10 ** (1.5 + 0.1 * np.arange(25)))
    ms = 10 * np.log10(E.mean(0))
    o.append(float(np.polyfit(lf, ms, 1)[0]))
    pk = np.argsort(tot)[-3:]; qt = np.argsort(tot)[:5]
    o.append(float(np.polyfit(lf, D[pk].mean(0), 1)[0] - np.polyfit(lf, D[qt].mean(0), 1)[0]))
    lo = 10 * np.log10(E[:, :8].sum(1)); hi = 10 * np.log10(E[:, 12:].sum(1))
    o.append(float(np.corrcoef(lo, hi)[0, 1]) if lo.std() > 1e-6 and hi.std() > 1e-6 else 0.0)
    o.append(float((~rows).sum()))
    out[:] = np.nan_to_num(np.array(o, float))
    return out


def extra_many(db):
    return np.stack([extra(d) for d in db])
