#!/usr/bin/env python3
"""Forensic EDA of Test.csv — read-only analysis, no upload."""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "reports" / "forensics"
OUT.mkdir(parents=True, exist_ok=True)

TEST_BANDS = [
    "31.6", "39.8", "50.1", "63.1", "79.4", "100", "125.9", "158.5",
    "199.5", "251.2", "316.2", "398.1", "501.2", "631", "794.3", "1000",
    "1258.9", "1584.9", "1995.3", "2511.9", "3162.3", "3981.1", "5011.9",
    "6309.6", "7943.3",
]
CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))
N_MIN, N_BAND = 15, 25


def log(msg: str) -> None:
    print(msg, flush=True)


def load_cube():
    test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str})
    feat = [c for c in test.columns if c != "ID"]
    db = test[feat].to_numpy(np.float64).reshape(-1, N_MIN, N_BAND)
    ids = test["ID"].to_numpy()
    return ids, db


def db_to_lin(db):
    e = np.full(db.shape, np.nan, np.float64)
    good = np.isfinite(db)
    e[good] = np.power(10.0, db[good] / 10.0)
    return e


def main():
    t0 = time.time()
    ids, db = load_cube()
    e = db_to_lin(db)
    mask = np.isfinite(db)
    n = len(db)
    log(f"Loaded {n} windows")

    # ---------- missingness vs index / energy ----------
    miss_min = ~mask.any(axis=2)  # wait: minute missing if ALL bands nan, or ANY?
    # earlier: when a minute is missing, all 25 are nan
    min_all_nan = ~np.isfinite(db).any(axis=2)
    min_any_nan = ~np.isfinite(db).all(axis=2)
    log(f"minutes all-nan vs any-nan equal? {np.array_equal(min_all_nan, min_any_nan)}")
    log(f"missing minute fractions: {min_all_nan.mean(axis=0)}")

    tot_e = np.nansum(e, axis=(1, 2))
    n_complete = (~min_all_nan).sum(axis=1)
    miss_m01 = min_all_nan[:, 0]
    miss_m15 = min_all_nan[:, 14]

    log("\n=== MISSINGNESS vs INDEX / ENERGY ===")
    # by row index bins
    for lo, hi in [(0, 300), (300, 600), (600, 900), (900, 1200), (1200, 1500)]:
        sl = slice(lo, hi)
        log(f"  rows {lo:4d}-{hi:4d}: p(miss m01)={miss_m01[sl].mean():.3f}  "
            f"p(miss m15)={miss_m15[sl].mean():.3f}  "
            f"median log10 totE={np.median(np.log10(np.maximum(tot_e[sl],1))):.3f}  "
            f"mean n_complete={n_complete[sl].mean():.2f}")

    # ID hex as int? objectid timestamp?
    def oid_time(s):
        try:
            return int(s[:8], 16)
        except Exception:
            return -1
    oid_ts = np.array([oid_time(i) for i in ids])
    log(f"ID prefix as hex int: min={oid_ts.min()} max={oid_ts.max()} unique={len(np.unique(oid_ts))}")
    log(f"ID prefix correlated with row index? {np.corrcoef(np.arange(n), oid_ts)[0,1]:.4f}")
    # are IDs sorted?
    log(f"IDs lexicographically sorted? {list(ids)==sorted(ids)}")
    log(f"unique ID prefixes 2-char: {len(set(i[:2] for i in ids))}")

    # missing vs energy
    log(f"median totE miss_m01={np.median(tot_e[miss_m01]):.3e}  not={np.median(tot_e[~miss_m01]):.3e}")
    log(f"median totE miss_m15={np.median(tot_e[miss_m15]):.3e}  not={np.median(tot_e[~miss_m15]):.3e}")

    # both missing?
    log(f"miss both m01 and m15: {(miss_m01 & miss_m15).sum()}")
    log(f"miss neither: {(~miss_m01 & ~miss_m15).sum()}")
    log(f"only m01: {(miss_m01 & ~miss_m15).sum()}  only m15: {(~miss_m01 & miss_m15).sum()}")
    # other minutes
    log(f"windows with missing in minutes 2-14: {min_all_nan[:,1:14].any(axis=1).sum()}")
    for m in range(15):
        idx = np.where(min_all_nan[:, m])[0]
        log(f"  missing minute {m+1}: n={len(idx)}  first row idxs {idx[:8].tolist()}  "
            f"contiguous runs?")

    # run-length of missing m01
    def runs(b):
        out = []
        i = 0
        while i < len(b):
            if b[i]:
                j = i
                while j < len(b) and b[j]:
                    j += 1
                out.append((i, j, j-i))
                i = j
            else:
                i += 1
        return out
    r1 = runs(miss_m01)
    log(f"miss m01 runs: n_runs={len(r1)}  longest={max(r[2] for r in r1) if r1 else 0}  "
        f"mean={np.mean([r[2] for r in r1]) if r1 else 0:.2f}")
    log(f"  first 10 runs: {r1[:10]}")

    # ---------- dB rounding / quantization ----------
    finite = db[mask]
    # unique step
    uf = np.unique(np.round(finite, 6))
    diffs = np.diff(np.sort(uf))
    log(f"\n=== QUANTIZATION ===")
    log(f"n finite={len(finite)} unique values={len(uf)} min step among unique={diffs.min() if len(diffs) else None}")
    log(f"fraction exactly 0.1 dB grid: {np.mean(np.isclose(finite, np.round(finite,1), atol=1e-8)):.6f}")
    log(f"fraction exactly 0.01 dB grid: {np.mean(np.isclose(finite, np.round(finite,2), atol=1e-8)):.6f}")

    # ---------- pairwise SHIFT / OVERLAP of windows ----------
    log("\n=== PAIRWISE SHIFT MATCH (dB, 0.1 tolerance) ===")
    # For lag L=1..14, compare window i minutes L:15 with window j minutes 0:15-L
    # Use only finite cells; require enough overlapping finite minutes
    # Hash each minute (round 0.1) for speed, then confirm
    # hash of 25-band rounded vector; nan minutes get None
    minute_hash = np.empty((n, N_MIN), dtype=object)
    for i in range(n):
        for m in range(N_MIN):
            if not mask[i, m].all():
                minute_hash[i, m] = None
            else:
                minute_hash[i, m] = np.round(db[i, m], 1).astype(np.float32).tobytes()

    # inverted index: hash -> list of (window, minute)
    from collections import defaultdict
    inv = defaultdict(list)
    for i in range(n):
        for m in range(N_MIN):
            h = minute_hash[i, m]
            if h is not None:
                inv[h].append((i, m))

    # collisions: a minute vector appearing in >1 (window,minute)
    multi = {h: v for h, v in inv.items() if len(v) > 1}
    log(f"unique finite minutes: {len(inv)}  hashes appearing >1 time: {len(multi)}")
    log(f"total (window,min) involved in a repeated hash: {sum(len(v) for v in multi.values())}")

    # How many times does a hash repeat?
    reps = np.array([len(v) for v in multi.values()])
    if len(reps):
        log(f"  repeat counts: min={reps.min()} median={np.median(reps)} max={reps.max()} "
            f"n_hashes with rep>=2 {len(reps)} >=3 {(reps>=3).sum()} >=5 {(reps>=5).sum()} >=10 {(reps>=10).sum()}")

    # For each repeated hash, are they consistent with a lag relationship?
    # Collect all pairs (i,m) (j,k) sharing a minute, i<j
    shift_counts = defaultdict(int)  # lag = m-k  means i is ahead of j by lag minutes? 
    pair_lags = defaultdict(list)  # (i,j) -> list of (m_i, m_j)
    n_pair_minutes = 0
    for h, locs in multi.items():
        for a in range(len(locs)):
            for b in range(a+1, len(locs)):
                i, mi = locs[a]
                j, mj = locs[b]
                if i == j:
                    continue  # same window two minutes identical??
                n_pair_minutes += 1
                if i > j:
                    i, j, mi, mj = j, i, mj, mi
                pair_lags[(i, j)].append((mi, mj))
                shift_counts[mi - mj] += 1

    log(f"pairs of (window,minute) sharing exact 0.1dB spectrum (i!=j): {n_pair_minutes}")
    log(f"unique window pairs that share at least one minute: {len(pair_lags)}")
    log(f"shift (m_i - m_j) histogram among shared minutes: {dict(sorted(shift_counts.items()))}")

    # same-window repeated minutes (identical consecutive minutes?)
    same_win_dups = 0
    for h, locs in multi.items():
        by_w = defaultdict(list)
        for i, m in locs:
            by_w[i].append(m)
        for i, ms in by_w.items():
            if len(ms) > 1:
                same_win_dups += 1
    log(f"windows that have two+ identical finite minutes (exact 0.1dB): {same_win_dups}")

    # For window pairs, check if a consistent lag explains all overlapping minutes
    consistent = []
    for (i, j), pairs in pair_lags.items():
        lags = {mi - mj for mi, mj in pairs}
        consistent.append(((i, j), pairs, lags))
    n_consistent = sum(1 for _, _, lags in consistent if len(lags) == 1)
    log(f"window pairs with a SINGLE consistent lag among shared minutes: {n_consistent} / {len(consistent)}")

    # How many minutes do consistent-lag pairs share?
    if n_consistent:
        shared_lens = []
        lag_hist = defaultdict(int)
        examples = []
        for (i, j), pairs, lags in consistent:
            if len(lags) != 1:
                continue
            lag = next(iter(lags))
            lag_hist[lag] += 1
            shared_lens.append(len(pairs))
            if len(examples) < 15:
                examples.append((i, j, lag, len(pairs), ids[i], ids[j]))
        log(f"  shared-minute count among consistent pairs: min={min(shared_lens)} med={np.median(shared_lens)} max={max(shared_lens)}")
        log(f"  lag histogram (m_i-m_j): {dict(sorted(lag_hist.items()))}")
        log(f"  examples (i,j,lag,n_shared,id_i,id_j): {examples[:10]}")

        # For consistent lag L = mi-mj, window i minute m should equal window j minute m-L
        # Verify FULL overlap (all expected minutes), not just the ones that hashed together
        full_overlap = 0
        almost = 0  # all but missing
        overlap_report = []
        for (i, j), pairs, lags in consistent:
            if len(lags) != 1:
                continue
            lag = next(iter(lags))  # mi = mj + lag  => i is lag minutes "later" than j if lag>0?
            # if lag = mi-mj = 2, then i's minute 5 = j's minute 3, so i starts 2 minutes later than j
            # Expected comparable minutes:
            # for mj in 0..14, mi=mj+lag in 0..14
            if lag >= 0:
                mj_range = range(0, 15 - lag)
                expected = [(mj + lag, mj) for mj in mj_range]
            else:
                mi_range = range(0, 15 + lag)
                expected = [(mi, mi - lag) for mi in mi_range]
            n_exp = len(expected)
            n_both_finite = 0
            n_match = 0
            n_close = 0  # 0.5 dB
            max_abs = 0.0
            for mi, mj in expected:
                fi = mask[i, mi].all()
                fj = mask[j, mj].all()
                if fi and fj:
                    n_both_finite += 1
                    d = np.abs(db[i, mi] - db[j, mj])
                    mx = float(np.nanmax(d))
                    max_abs = max(max_abs, mx)
                    if mx <= 0.1001:
                        n_match += 1
                    if mx <= 0.5:
                        n_close += 1
            if n_both_finite and n_match == n_both_finite:
                full_overlap += 1
            elif n_both_finite and n_close == n_both_finite:
                almost += 1
            overlap_report.append(dict(i=int(i), j=int(j), lag=int(lag),
                                      n_exp=n_exp, n_both=n_both_finite,
                                      n_match=n_match, n_close=n_close, max_abs=max_abs))
        log(f"  FULL exact overlap (every jointly-finite expected minute matches 0.1dB): {full_overlap}")
        log(f"  all expected minutes within 0.5 dB: {almost}")
        # save
        pd.DataFrame(overlap_report).to_csv(OUT / "window_shift_pairs.csv", index=False)
        n_match_arr = np.array([r["n_match"] for r in overlap_report])
        n_both_arr = np.array([r["n_both"] for r in overlap_report])
        log(f"  match/both distribution: pairs with n_match>=10: {(n_match_arr>=10).sum()}  "
            f">=12: {(n_match_arr>=12).sum()}  ==n_both & n_both>=8: {((n_match_arr==n_both_arr)&(n_both_arr>=8)).sum()}")

    # ---------- background similarity (quiet-minute spectrum) ----------
    log("\n=== QUIET-MINUTE / MIN-SPECTRUM CLUSTERING ===")
    # For each window, spectrum of quietest complete minute, and min-over-minutes (linear then back)
    quiet_spec = np.full((n, 25), np.nan)
    min_spec_db = np.full((n, 25), np.nan)
    min_spec_lin_db = np.full((n, 25), np.nan)
    for i in range(n):
        complete = mask[i].all(axis=1)
        if complete.any():
            me = np.nansum(e[i], axis=1)
            me = np.where(complete, me, np.inf)
            q = int(np.argmin(me))
            quiet_spec[i] = db[i, q]
        # min dB over finite minutes (per band)
        min_spec_db[i] = np.nanmin(db[i], axis=0)
        min_spec_lin_db[i] = 10 * np.log10(np.nanmin(e[i], axis=0))

    # hash quiet specs at 0.1 and 0.5 and 1.0 dB
    for dec, name in [(1, "0.1dB"), (0, "1dB"), (0, "1dB")]:
        pass
    def cluster_specs(arr, ndigits):
        invc = defaultdict(list)
        for i in range(n):
            if not np.isfinite(arr[i]).all():
                continue
            h = np.round(arr[i], ndigits).astype(np.float32).tobytes()
            invc[h].append(i)
        sizes = np.array([len(v) for v in invc.values()])
        return invc, sizes
    for label, arr, nd in [
        ("quiet_min 0.1dB", quiet_spec, 1),
        ("quiet_min 0.5dB", quiet_spec, 1),  # will also do 0 via round 0
        ("quiet_min 1dB", quiet_spec, 0),
        ("min_db 0.1dB", min_spec_db, 1),
        ("min_db 1dB", min_spec_db, 0),
        ("min_lin 0.1dB", min_spec_lin_db, 1),
        ("min_lin 1dB", min_spec_lin_db, 0),
    ]:
        invc, sizes = cluster_specs(arr, nd)
        log(f"  {label}: unique={len(invc)}  max_cluster={sizes.max()}  "
            f"clusters>=2={(sizes>=2).sum()}  windows in clusters>=2={sizes[sizes>=2].sum() if (sizes>=2).any() else 0}")

    # Also relative spectrum (subtract median) to catch calibration offsets
    quiet_rel = quiet_spec - np.nanmedian(quiet_spec, axis=1, keepdims=True)
    invc, sizes = cluster_specs(quiet_rel, 1)
    log(f"  quiet_rel (minus median) 0.1dB: unique={len(invc)} max={sizes.max()} cl>=2={(sizes>=2).sum()}")
    invc, sizes = cluster_specs(quiet_rel, 0)
    log(f"  quiet_rel (minus median) 1dB: unique={len(invc)} max={sizes.max()} cl>=2={(sizes>=2).sum()}")

    # ---------- SVD / low-rank of each window ----------
    log("\n=== PER-WINDOW SVD (linear energy, complete minutes only) ===")
    evr = []  # explained variance ratios of first 3 components
    for i in range(n):
        complete = mask[i].all(axis=1)
        if complete.sum() < 3:
            evr.append([np.nan, np.nan, np.nan])
            continue
        X = e[i, complete, :]
        # also try log
        X = np.log10(np.maximum(X, 1e-30))
        X = X - X.mean(axis=0, keepdims=True)
        try:
            s = np.linalg.svd(X, compute_uv=False)
        except np.linalg.LinAlgError:
            evr.append([np.nan]*3)
            continue
        p = (s**2) / np.maximum((s**2).sum(), 1e-30)
        evr.append([p[0] if len(p)>0 else np.nan, p[1] if len(p)>1 else np.nan, p[2] if len(p)>2 else np.nan])
    evr = np.array(evr)
    log(f"  log-energy, mean-centered over minutes, EVR1/2/3 mean: {np.nanmean(evr,0)}")
    log(f"  EVR1 quantiles: {np.nanpercentile(evr[:,0],[10,25,50,75,90,95])}")
    log(f"  fraction EVR1>0.8 {np.nanmean(evr[:,0]>0.8):.3f}  >0.9 {np.nanmean(evr[:,0]>0.9):.3f}  >0.95 {np.nanmean(evr[:,0]>0.95):.3f}")

    # linear energy without log, median-normalized? 
    evr2 = []
    for i in range(n):
        complete = mask[i].all(axis=1)
        if complete.sum() < 3:
            evr2.append([np.nan]*3)
            continue
        X = e[i, complete, :]
        # divide by median spectrum so we look at temporal residuals
        med = np.median(X, axis=0)
        X = X / np.maximum(med, 1e-30)
        X = X - 1.0  # excess over median
        s = np.linalg.svd(X, compute_uv=False)
        p = (s**2) / np.maximum((s**2).sum(), 1e-30)
        evr2.append([p[0] if len(p)>0 else np.nan, p[1] if len(p)>1 else np.nan, p[2] if len(p)>2 else np.nan])
    evr2 = np.array(evr2)
    log(f"  linear residual over median spectrum, EVR1/2/3 mean: {np.nanmean(evr2,0)}")
    log(f"  EVR1 quantiles: {np.nanpercentile(evr2[:,0],[10,25,50,75,90,95])}")
    log(f"  fraction EVR1>0.8 {np.nanmean(evr2[:,0]>0.8):.3f}  >0.9 {np.nanmean(evr2[:,0]>0.9):.3f}  >0.95 {np.nanmean(evr2[:,0]>0.95):.3f}")

    # ---------- temporal / spectral shapes of "excess" ----------
    log("\n=== EXCESS ENERGY SHAPES ===")
    # floor = per-band 20th percentile or min of complete minutes
    floor = np.nanquantile(e, 0.2, axis=1)  # (n,25)
    excess = np.clip(e - floor[:, None, :], 0, None)
    excess = np.where(mask, excess, np.nan)
    # temporal envelope of excess (sum over freq), normalized
    env = np.nansum(excess, axis=2)
    env_n = env / np.maximum(np.nanmax(env, axis=1, keepdims=True), 1e-30)
    # spectral template of excess (sum over time), normalized
    sp = np.nansum(excess, axis=1)
    sp_n = sp / np.maximum(np.nansum(sp, axis=1, keepdims=True), 1e-30)

    # contrast
    tot = np.nansum(e, axis=(1, 2))
    exs = np.nansum(excess, axis=(1, 2))
    phys_share = exs / np.maximum(tot, 1e-30)
    log(f"  physics q20 share: mean={phys_share.mean():.3f}  med={np.median(phys_share):.3f}  "
        f"p10={np.percentile(phys_share,10):.3f} p90={np.percentile(phys_share,90):.3f} max={phys_share.max():.3f}")

    # which bands carry excess?
    band_ex_frac = np.nanmean(sp_n, axis=0)
    log(f"  mean excess spectral fraction by band:")
    for b, c, f in zip(range(25), CENTRES, band_ex_frac):
        log(f"    {c:8.1f} Hz  {f:.4f}")

    # average envelope for high-contrast vs low-contrast
    contrast = np.nanmax(np.nansum(e,1),1) / np.maximum(np.nanmedian(np.nansum(e,1),1), 1e-30)
    log(f"  peak/median contrast quantiles {np.percentile(contrast, [10,25,50,75,90,95,99])}")

    # ---------- plots ----------
    log("\n=== PLOTS ===")
    # pick examples: high contrast, low contrast, missing m01, missing m15, median
    order_c = np.argsort(contrast)
    picks = {
        "low_contrast_p05": int(order_c[int(0.05*n)]),
        "median_contrast": int(order_c[n//2]),
        "high_contrast_p90": int(order_c[int(0.90*n)]),
        "high_contrast_p99": int(order_c[int(0.99*n)]),
        "max_contrast": int(order_c[-1]),
    }
    # a fully finite one among high contrast
    for i in order_c[::-1]:
        if mask[i].all():
            picks["high_contrast_complete"] = int(i)
            break
    for i in np.where(miss_m01 & ~miss_m15)[0][:1]:
        picks["miss_m01"] = int(i)
    for i in np.where(miss_m15)[0][:1]:
        picks["miss_m15"] = int(i)

    def plot_window(i, title, path):
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        ax = axes[0, 0]
        im = ax.imshow(db[i].T, aspect="auto", origin="lower", cmap="viridis")
        ax.set_title(f"dB  ID={ids[i][:12]}…")
        ax.set_xlabel("minute")
        ax.set_ylabel("band index (low→high)")
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax = axes[0, 1]
        linp = np.log10(np.maximum(e[i], 1e-30))
        linp = np.where(mask[i], linp, np.nan)
        im = ax.imshow(linp.T, aspect="auto", origin="lower", cmap="magma")
        ax.set_title("log10 linear energy")
        ax.set_xlabel("minute")
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax = axes[1, 0]
        for name, sl, col in [("low 31-50Hz", slice(0,3), "C0"), ("mid 63-1000", slice(3,16), "C1"), ("high >1kHz", slice(16,25), "C2")]:
            ye = np.nansum(e[i, :, sl], axis=1)
            ax.semilogy(np.arange(1, 16), ye, marker="o", label=name, color=col)
        ax.set_xlabel("minute")
        ax.set_ylabel("linear energy (sum of bands)")
        ax.legend(fontsize=8)
        ax.set_title(f"temporal energy  contrast={contrast[i]:.2f}")
        ax = axes[1, 1]
        # spectrum of quiet vs loud minute
        complete = mask[i].all(axis=1)
        if complete.any():
            me = np.where(complete, np.nansum(e[i],1), np.nan)
            q = int(np.nanargmin(me))
            lo = int(np.nanargmax(me))
            ax.semilogx(CENTRES, db[i, q], marker="o", label=f"quiet min {q+1}")
            ax.semilogx(CENTRES, db[i, lo], marker="s", label=f"loud min {lo+1}")
            ax.semilogx(CENTRES, 10*np.log10(np.maximum(e[i, lo]-e[i, q], 1e-30)),
                        marker="^", label="10log10(loud-quiet) lin")
        ax.set_xlabel("Hz")
        ax.set_ylabel("dB")
        ax.legend(fontsize=8)
        ax.set_title("quiet vs loud spectrum")
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)

    for name, i in picks.items():
        plot_window(i, name, OUT / f"window_{name}.png")
        log(f"  plotted {name} idx={i} contrast={contrast[i]:.2f} missm01={miss_m01[i]} missm15={miss_m15[i]}")

    # grid of 12 high-contrast and 12 random
    def plot_grid(indices, path, title):
        fig, axes = plt.subplots(3, 4, figsize=(14, 9))
        for ax, i in zip(axes.ravel(), indices):
            ax.imshow(db[i].T, aspect="auto", origin="lower", cmap="viridis")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{i} c={contrast[i]:.1f}", fontsize=8)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)

    plot_grid(order_c[-12:][::-1], OUT / "grid_high_contrast.png", "12 highest peak/median contrast (dB)")
    rng = np.random.default_rng(0)
    plot_grid(rng.choice(n, 12, replace=False), OUT / "grid_random.png", "12 random windows (dB)")
    plot_grid(order_c[:12], OUT / "grid_low_contrast.png", "12 lowest contrast (dB)")

    # mean excess envelope / spectrum split by contrast
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for lab, sl in [("low c p0-30", contrast < np.percentile(contrast, 30)),
                    ("mid", (contrast >= np.percentile(contrast, 30)) & (contrast < np.percentile(contrast, 70))),
                    ("high c p70-100", contrast >= np.percentile(contrast, 70))]:
        axes[0].plot(np.arange(1, 16), np.nanmean(env_n[sl], 0), marker="o", label=lab)
        axes[1].semilogx(CENTRES, np.nanmean(sp_n[sl], 0), marker="o", label=lab)
    axes[0].set_title("mean normalized excess temporal envelope")
    axes[0].set_xlabel("minute")
    axes[0].legend(fontsize=8)
    axes[1].set_title("mean normalized excess spectrum")
    axes[1].set_xlabel("Hz")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "excess_shapes.png", dpi=120)
    plt.close(fig)

    # ---------- correlation structure of flattened windows ----------
    log("\n=== WINDOW-WINDOW CORRELATION (log energy, complete cells) ===")
    # Use mean-centered log spectrum of each window (25) and full 375 vector on a subsample
    # For speed: correlation of 25-band median spectra
    med_spec = np.nanmedian(db, axis=1)  # (n,25)
    # fill nan with column median
    colmed = np.nanmedian(med_spec, axis=0)
    ms = np.where(np.isfinite(med_spec), med_spec, colmed)
    ms = ms - ms.mean(axis=1, keepdims=True)
    # cosine similarity
    ms_n = ms / np.maximum(np.linalg.norm(ms, axis=1, keepdims=True), 1e-30)
    # this is 1500x1500 — fine
    sim = ms_n @ ms_n.T
    np.fill_diagonal(sim, -np.inf)
    # for each window, best match
    best = sim.max(axis=1)
    log(f"  best median-spectrum cosine (mean-centered dB) quantiles: {np.percentile(best, [50,75,90,95,99,100])}")
    log(f"  fraction best>0.99 {np.mean(best>0.99):.3f}  >0.95 {np.mean(best>0.95):.3f}  >0.90 {np.mean(best>0.90):.3f}")
    # count partners above 0.99
    n_hi = (sim > 0.99).sum(axis=1)
    log(f"  partners with cos>0.99: mean={n_hi.mean():.2f} max={n_hi.max()}  windows with >=1: {(n_hi>=1).sum()}")

    # Save key arrays
    np.savez_compressed(
        OUT / "forensic_arrays.npz",
        ids=ids,
        contrast=contrast,
        phys_share_q20=phys_share,
        evr_log=evr,
        evr_linresid=evr2,
        miss_m01=miss_m01,
        miss_m15=miss_m15,
        tot_e=tot_e,
    )
    log(f"\nDone forensic pass 1 in {time.time()-t0:.1f}s  outputs in {OUT}")


if __name__ == "__main__":
    main()
