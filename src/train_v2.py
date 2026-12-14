#!/usr/bin/env python3
"""v2: official-addition fingerprint (broadband / high-frequency residual)
plus rank-1 linear-energy unmixing. Does not upload anything.
"""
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
SUBS = ROOT / "submissions"
REPORTS = ROOT / "reports"
FORE = REPORTS / "forensics"
FORE.mkdir(parents=True, exist_ok=True)
SEED = 42
BENCH_RMSE = 0.246132174  # public RMSE of the official constant-0.1 benchmark

COMMON = [
    "TOL_31.6", "TOL_39.8", "TOL_50.1", "TOL_63.1", "TOL_79.4", "TOL_100",
    "TOL_125.9", "TOL_158.5", "TOL_199.5", "TOL_251.2", "TOL_316.2", "TOL_398.1",
    "TOL_501.2", "TOL_631", "TOL_794.3", "TOL_1000", "TOL_1258.9", "TOL_1584.9",
    "TOL_1995.3", "TOL_2511.9", "TOL_3162.3", "TOL_3981.1", "TOL_5011.9",
    "TOL_6309.6", "TOL_7943.3",
]
CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))


def log(msg: str) -> None:
    print(msg, flush=True)


def load_test():
    test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str})
    sample = pd.read_csv(DATA / "sample_submission.csv", dtype={"ID": str})
    feat = [c for c in test.columns if c != "ID"]
    db = test[feat].to_numpy(np.float64).reshape(-1, 15, 25)
    return test["ID"].to_numpy(), db, sample


def load_sa_windows(cap_per_file=400, stride=25, seed=0):
    out = []
    for f in sorted((DATA / "acoustics").glob("*.parquet")):
        df = pd.read_parquet(f, columns=["recorder", "t", "dur"] + COMMON)
        df = df.sort_values(["recorder", "t"])
        Xall = df[COMMON].to_numpy(np.float64)
        dur = df["dur"].to_numpy()
        t = pd.to_datetime(df["t"]).to_numpy()
        rec = df["recorder"].to_numpy()
        valid = (dur >= 55) & np.isfinite(Xall).all(1) & (np.nanmin(Xall, 1) >= 0)
        i, n, kept = 0, len(df), []
        while i + 15 <= n and len(kept) < cap_per_file:
            if rec[i] == rec[i + 14] and valid[i : i + 15].all():
                dt = np.diff(t[i : i + 15]).astype("timedelta64[s]").astype(np.int64)
                if np.all((dt >= 50) & (dt <= 70)):
                    kept.append(Xall[i : i + 15].copy())
                    i += stride
                    continue
            i += 1
        if kept:
            out.append(np.stack(kept))
            log(f"  SA {f.name}: {len(kept)} windows")
    return np.concatenate(out, 0) if out else np.zeros((0, 15, 25))


# Default fingerprint thresholds (tuned for rare SA false alarms, TEST moment ~ benchmark)
DEFAULTS = dict(
    min_thr=8.0,
    min_bands=10,
    high_frac_min=0.15,
    tilt_min=2.0,
    min_jump=6.0,
    evr_min=0.7,
    min_ev_minutes=1,
)


def _event_mask(db_i, mask_i, min_thr, min_bands):
    Bdb = np.nanmedian(db_i, axis=0)
    boost = db_i - Bdb
    cnt = np.array([
        np.sum((boost[t, 5:] >= min_thr) & mask_i[t, 5:]) for t in range(15)
    ])
    ev = cnt >= min_bands
    return ev, Bdb, boost, cnt


def _fingerprint(db_i, e_i, mask_i, ev, Bdb):
    nonev = (~ev) & mask_i.all(1)
    B = np.nanmedian(e_i[nonev], 0) if nonev.sum() else 10 ** (Bdb / 10.0)
    Vmean = np.clip(np.nanmean(e_i[ev] - B, 0), 0, None) if ev.any() else np.zeros(25)
    ssum = max(Vmean.sum(), 1e-30)
    high_frac = float(Vmean[16:].sum() / ssum)
    mid_frac = float(Vmean[5:16].sum() / ssum)
    with np.errstate(divide="ignore"):
        Vdb = 10 * np.log10(np.maximum(Vmean, 1e-30))
    tilt = float(np.mean(Vdb[16:]) - np.mean(Vdb[:5]))
    R = np.nan_to_num(np.clip(e_i[ev] - B, 0, None), nan=0.0) if ev.any() else np.zeros((1, 25))
    if ev.sum() >= 2 and np.any(R > 0):
        _, S, _ = np.linalg.svd(R, full_matrices=False)
        evr1 = float((S[0] ** 2) / max((S ** 2).sum(), 1e-30))
    else:
        evr1 = 1.0 if ev.sum() == 1 else 0.0
    mh = np.nanmean(db_i[:, 5:], 1)
    ev_idx = np.where(ev)[0]
    if len(ev_idx):
        t0 = ev_idx[0]
        if t0 > 0 and np.isfinite(mh[t0]) and np.isfinite(mh[t0 - 1]):
            jump = float(mh[t0] - mh[t0 - 1])
        else:
            jump = 0.0
    else:
        jump = 0.0
    return dict(
        high_frac=high_frac, mid_frac=mid_frac, tilt=tilt, evr1=evr1,
        jump=jump, n_ev=int(ev.sum()), Vmean=Vmean, B=B,
    )


def _is_official(fp, cfg):
    return (
        fp["n_ev"] >= cfg["min_ev_minutes"]
        and fp["high_frac"] >= cfg["high_frac_min"]
        and fp["tilt"] >= cfg["tilt_min"]
        and fp["evr1"] >= cfg["evr_min"]
        and (fp["jump"] >= cfg["min_jump"] or fp["n_ev"] >= 2)
    )


def _official_score(fp):
    """Continuous 0-1 evidence that this is a synthetic / official-like addition."""
    return float(np.clip(
        0.35 * np.clip(fp["high_frac"] / 0.30, 0, 1)
        + 0.25 * np.clip((fp["tilt"] + 10) / 30.0, 0, 1)
        + 0.20 * np.clip(fp["jump"] / 15.0, 0, 1)
        + 0.20 * np.clip((fp["evr1"] - 0.6) / 0.4, 0, 1),
        0, 1,
    ))


def _rank1_share(e_i, db_i, mask_i, ev, Bdb):
    """Interpolate background in dB through the event; rank-1 residual in linear energy."""
    tot = np.where(mask_i, np.nan_to_num(e_i, nan=0.0), 0.0)
    den = tot.sum()
    if den <= 0 or not ev.any():
        return 0.0
    Btf = np.full((15, 25), np.nan)
    for f in range(25):
        xs = np.where((~ev) & mask_i[:, f])[0]
        if len(xs) >= 2:
            Btf[:, f] = np.interp(np.arange(15), xs, db_i[xs, f])
        elif len(xs) == 1:
            Btf[:, f] = db_i[xs[0], f]
        else:
            Btf[:, f] = Bdb[f]
    Be = 10 ** (Btf / 10.0)
    R = np.nan_to_num(np.clip(e_i[ev] - Be[ev], 0.0, None), nan=0.0)
    if ev.sum() >= 2 and np.any(R > 0):
        U, S, Vt = np.linalg.svd(R, full_matrices=False)
        Vhat = np.clip(S[0] * U[:, :1] * Vt[:1, :], 0.0, None)
    else:
        Vhat = R
    add = np.zeros_like(e_i)
    add[ev] = Vhat
    add = np.where(mask_i, add, 0.0)
    return float(np.clip(add.sum() / den, 0.0, 1.0))


def predict(db, cfg=None):
    cfg = dict(DEFAULTS if cfg is None else {**DEFAULTS, **cfg})
    n = len(db)
    mask = np.isfinite(db)
    e = np.where(mask, 10 ** (db / 10.0), np.nan)
    shares = np.zeros(n)
    scores = np.zeros(n)
    flags = np.zeros(n, dtype=int)
    fps = []
    for i in range(n):
        ev, Bdb, boost, cnt = _event_mask(db[i], mask[i], cfg["min_thr"], cfg["min_bands"])
        if ev.sum() < cfg["min_ev_minutes"]:
            fps.append(None)
            continue
        fp = _fingerprint(db[i], e[i], mask[i], ev, Bdb)
        fps.append(fp)
        scores[i] = _official_score(fp)
        if _is_official(fp, cfg):
            flags[i] = 1
            shares[i] = _rank1_share(e[i], db[i], mask[i], ev, Bdb)
    return shares, scores, flags, fps


def summarize(shares, flags, label, scores=None):
    rmse01 = float(np.sqrt(np.mean((shares - 0.1) ** 2)))
    log(
        f"  {label:18s} p_ev={flags.mean():.3f}  mean={shares.mean():.3f}  "
        f"med={np.median(shares):.3f}  p90={np.percentile(shares,90):.3f}  "
        f"std={shares.std():.3f}  zero={(shares==0).mean():.3f}  "
        f"RMSE(·,0.1)={rmse01:.4f}  (bench {BENCH_RMSE:.4f})"
    )
    return rmse01


def make_synthetic(sa, templates, n, rng, p_zero=0.65):
    """Add official-like rank-1 passages into SA backgrounds. Return db, true share, flag."""
    db = np.zeros((n, 15, 25), np.float64)
    share = np.zeros(n)
    flag = np.zeros(n, dtype=int)
    # template spectra: normalized linear
    T = np.array([t / t.sum() for t in templates if np.isfinite(t).all() and t.sum() > 0])
    if len(T) == 0:
        raise RuntimeError("no templates")
    for i in range(n):
        bg = sa[int(rng.integers(0, len(sa)))].astype(np.float64)
        # occasional missing first/last minute like Test
        if rng.random() < 0.42:
            bg[0] = np.nan
        if rng.random() < 0.067:
            bg[-1] = np.nan
        e_bg = np.where(np.isfinite(bg), 10 ** (bg / 10.0), np.nan)
        if rng.random() < p_zero:
            mix = e_bg
            add = np.zeros_like(e_bg)
            added = False
        else:
            S = T[int(rng.integers(0, len(T)))].copy()
            # mild smooth spectral tilt (relative acoustic channel)
            tilt = rng.normal(0, 2.0)  # dB/decade-ish
            S = S * 10 ** ((tilt / 10.0) * (np.linspace(-1, 1, 25)))
            S = S / S.sum()
            width = int(rng.integers(2, 7))
            start = int(rng.integers(0, 15 - width + 1))
            env = np.zeros(15)
            hann = np.hanning(width + 2)[1:-1]
            env[start : start + width] = np.clip(hann, 0.2, 1.0)
            # target share: heavy-tailed on (0.05, 0.85)
            s_tgt = float(np.clip(rng.beta(1.8, 2.5), 0.04, 0.85))
            mask_bg = np.isfinite(e_bg)
            bg_sum = np.nan_to_num(e_bg, nan=0.0)[mask_bg].sum()
            # add_tf = g * env[t] * S[f],  share = sum(add)/sum(bg+add)
            # sum(add) = g * sum_{t,f obs} env[t] S[f]
            obs_weight = 0.0
            for t in range(15):
                for f in range(25):
                    if mask_bg[t, f]:
                        obs_weight += env[t] * S[f]
            if obs_weight <= 0 or bg_sum <= 0:
                mix, add, added = e_bg, np.zeros_like(e_bg), False
            else:
                # s = add/(bg+add) => add = s/(1-s)*bg
                g = (s_tgt / (1 - s_tgt)) * bg_sum / obs_weight
                add = np.zeros_like(e_bg)
                for t in range(15):
                    add[t] = g * env[t] * S
                add = np.where(mask_bg, add, 0.0)
                mix = np.where(mask_bg, np.nan_to_num(e_bg, nan=0.0) + add, np.nan)
                added = True
        good = np.isfinite(mix) & (mix > 0)
        out = np.full((15, 25), np.nan)
        out[good] = 10.0 * np.log10(mix[good])
        # official-like 0.1 dB quantization
        out[good] = np.round(out[good], 1)
        db[i] = out
        if added:
            obs = np.isfinite(out)
            add_sum = np.where(obs, add, 0.0).sum()
            mix_sum = np.where(obs, np.nan_to_num(mix, nan=0.0), 0.0).sum()
            share[i] = float(np.clip(add_sum / max(mix_sum, 1e-30), 0, 1))
            flag[i] = 1
        else:
            share[i] = 0.0
            flag[i] = 0
    return db, share, flag


def verify_submission(path: Path, sample: pd.DataFrame) -> dict:
    sub = pd.read_csv(path, dtype={"ID": str})
    text = path.read_text()
    n_lines = text.count("\n")
    if not text.endswith("\n"):
        n_lines += 1
    vals = sub[["share_added_vessel", "score_added_vessel"]].to_numpy(np.float64)
    checks = {
        "columns": sub.columns.tolist() == ["ID", "share_added_vessel", "score_added_vessel"],
        "n_rows": len(sub) == 1500,
        "n_lines": n_lines == 1501,
        "id_unique": bool(sub["ID"].is_unique),
        "id_order": sub["ID"].tolist() == sample["ID"].tolist(),
        "finite": bool(np.isfinite(vals).all()),
        "in_unit_interval": bool(((vals >= 0) & (vals <= 1)).all()),
        "no_nan_pandas": bool(not sub.isna().any().any()),
    }
    desc = {}
    for c in ["share_added_vessel", "score_added_vessel"]:
        s = sub[c]
        desc[c] = {k: float(v) for k, v in dict(
            mean=s.mean(), std=s.std(), min=s.min(),
            p01=s.quantile(0.01), p05=s.quantile(0.05), p25=s.quantile(0.25),
            p50=s.quantile(0.50), p75=s.quantile(0.75), p95=s.quantile(0.95),
            p99=s.quantile(0.99), max=s.max(),
        ).items()}
    checks["distribution"] = desc
    checks["all_passed"] = all(checks[k] for k in [
        "columns", "n_rows", "n_lines", "id_unique", "id_order",
        "finite", "in_unit_interval", "no_nan_pandas",
    ])
    return checks


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    ids, db_te, sample = load_test()
    log("Loading SA windows for false-alarm + synthetic CV...")
    sa = load_sa_windows()
    log(f"SA windows: {len(sa)}")

    # --- Test + SA predictions with default fingerprint ---
    log("\n=== v2 fingerprint unmixing on TEST and natural SA ===")
    sh_te, sc_te, fl_te, fp_te = predict(db_te)
    sh_sa, sc_sa, fl_sa, fp_sa = predict(sa)
    summarize(sh_te, fl_te, "TEST v2")
    summarize(sh_sa, fl_sa, "SA (should be ~0)")

    # collect high-confidence TEST residual spectra as templates
    templates = []
    for fp, fl in zip(fp_te, fl_te):
        if fl and fp is not None and fp["high_frac"] >= 0.15:
            v = fp["Vmean"]
            if v.sum() > 0:
                templates.append(v.copy())
    log(f"Official-like residual templates from TEST: {len(templates)}")

    # --- Synthetic CV ---
    log("\n=== Synthetic CV (SA backgrounds + official-like rank-1 passages) ===")
    # two folds: split SA sites aren't tagged here, so random split of windows
    idx = rng.permutation(len(sa))
    sa_tr, sa_va = sa[idx[: len(idx)//2]], sa[idx[len(idx)//2 :]]
    # Use half the templates as if "learned", actually we use TEST templates
    # (transductive, no labels). For CV of the *estimator*, apply it to fresh mixes.
    db_syn, y_syn, f_syn = make_synthetic(sa_va, templates, 4000, rng, p_zero=0.60)
    log(f"  synthetic labels: mean={y_syn.mean():.3f}  zero={(y_syn==0).mean():.3f}  "
        f"RMSE(y,0.1)={np.sqrt(np.mean((y_syn-0.1)**2)):.4f}")
    sh_syn, sc_syn, fl_syn, _ = predict(db_syn)
    from sklearn.metrics import mean_squared_error, roc_auc_score
    pred = np.clip(sh_syn, 0, 1)
    rmse = float(np.sqrt(mean_squared_error(y_syn, pred)))
    auc = float(roc_auc_score(f_syn, sc_syn)) if len(np.unique(f_syn)) > 1 else None
    # constant 0.1 baseline on the same labels
    rmse_c = float(np.sqrt(mean_squared_error(y_syn, np.full_like(y_syn, 0.1))))
    log(f"  constant 0.1:  1-RMSE={1-rmse_c:.4f}  RMSE={rmse_c:.4f}")
    log(f"  v2 estimator:  1-RMSE={1-rmse:.4f}  RMSE={rmse:.4f}  AUC={auc:.4f}  "
        f"pred mean={pred.mean():.3f}  pred zero={(pred==0).mean():.3f}")
    # also report detected vs missed
    log(f"  recall of additions: {fl_syn[f_syn==1].mean():.3f}  "
        f"false-alarm on zeros: {fl_syn[f_syn==0].mean():.3f}")

    # A second synthetic with p_zero chosen so RMSE(y,0.1)≈0.246
    # (closer to the public benchmark moment)
    # quick search
    best_p, best_diff = 0.60, 99
    for p in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
        rng2 = np.random.default_rng(SEED + 7)
        _, y2, _ = make_synthetic(sa_va, templates, 2500, rng2, p_zero=p)
        d = abs(np.sqrt(np.mean((y2 - 0.1) ** 2)) - BENCH_RMSE)
        log(f"  p_zero={p:.2f}: label mean={y2.mean():.3f} RMSE(y,0.1)={np.sqrt(np.mean((y2-0.1)**2)):.4f}")
        if d < best_diff:
            best_diff, best_p = d, p
    log(f"  closest p_zero to benchmark moment: {best_p}")
    rng3 = np.random.default_rng(SEED + 99)
    db3, y3, f3 = make_synthetic(sa_va, templates, 4000, rng3, p_zero=best_p)
    sh3, sc3, fl3, _ = predict(db3)
    rmse3 = float(np.sqrt(mean_squared_error(y3, np.clip(sh3, 0, 1))))
    rmse3c = float(np.sqrt(mean_squared_error(y3, np.full_like(y3, 0.1))))
    auc3 = float(roc_auc_score(f3, sc3)) if len(np.unique(f3)) > 1 else None
    log(f"  matched-prior constant 0.1: 1-RMSE={1-rmse3c:.4f}")
    log(f"  matched-prior v2:           1-RMSE={1-rmse3:.4f}  RMSE={rmse3:.4f}  AUC={auc3:.4f}")
    log(f"  recall={fl3[f3==1].mean():.3f}  FA={fl3[f3==0].mean():.3f}")

    # --- write submission ---
    sub = sample.copy()
    sub["share_added_vessel"] = np.clip(sh_te, 0, 1)
    sub["score_added_vessel"] = np.clip(sc_te, 0, 1)
    out_path = SUBS / "sub_v2.csv"
    sub.to_csv(out_path, index=False)
    checks = verify_submission(out_path, sample)
    log(f"\nWrote {out_path}  checks_passed={checks['all_passed']}")
    log(json.dumps(checks["distribution"], indent=2))

    # a few diagnostic plots
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(sh_te, bins=40, color="C0", alpha=0.85)
    ax[0].axvline(0.1, color="k", ls="--", label="benchmark 0.1")
    ax[0].set_title("v2 predicted share on TEST")
    ax[0].legend()
    ax[1].hist(sh_te[fl_te == 1], bins=30, color="C1", alpha=0.85)
    ax[1].set_title("v2 share | detected official-like")
    fig.tight_layout()
    fig.savefig(FORE / "v2_share_hist.png", dpi=120)
    plt.close(fig)

    # mean residual spectrum of detected vs SA events (if any)
    specs_te = np.array([fp["Vmean"] / fp["Vmean"].sum() for fp, f in zip(fp_te, fl_te) if f and fp is not None])
    if len(specs_te):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.semilogx(CENTRES, specs_te.mean(0), marker="o", label=f"TEST detected n={len(specs_te)}")
        specs_sa = np.array([fp["Vmean"] / fp["Vmean"].sum() for fp, f in zip(fp_sa, fl_sa) if f and fp is not None])
        if len(specs_sa):
            ax.semilogx(CENTRES, specs_sa.mean(0), marker="s", label=f"SA detected n={len(specs_sa)}")
        ax.set_xlabel("Hz")
        ax.set_ylabel("mean normalized residual energy")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FORE / "v2_residual_spectrum.png", dpi=120)
        plt.close(fig)

    payload = dict(
        defaults=DEFAULTS,
        test=dict(
            p_event=float(fl_te.mean()),
            share_mean=float(sh_te.mean()),
            share_median=float(np.median(sh_te)),
            share_std=float(sh_te.std()),
            share_zero=float((sh_te == 0).mean()),
            rmse_vs_0p1=float(np.sqrt(np.mean((sh_te - 0.1) ** 2))),
            n_templates=len(templates),
        ),
        sa_false_alarm=dict(
            p_event=float(fl_sa.mean()),
            share_mean=float(sh_sa.mean()),
            rmse_vs_0p1=float(np.sqrt(np.mean((sh_sa - 0.1) ** 2))),
        ),
        synthetic_cv=dict(
            p_zero_used=0.60,
            y_mean=float(y_syn.mean()),
            constant_1mrmse=float(1 - rmse_c),
            v2_1mrmse=float(1 - rmse),
            v2_rmse=float(rmse),
            v2_auc=auc,
            recall=float(fl_syn[f_syn == 1].mean()) if (f_syn == 1).any() else 0.0,
            false_alarm=float(fl_syn[f_syn == 0].mean()) if (f_syn == 0).any() else 0.0,
        ),
        synthetic_matched_prior=dict(
            p_zero=best_p,
            y_mean=float(y3.mean()),
            y_rmse_vs_0p1=float(np.sqrt(np.mean((y3 - 0.1) ** 2))),
            constant_1mrmse=float(1 - rmse3c),
            v2_1mrmse=float(1 - rmse3),
            v2_rmse=float(rmse3),
            v2_auc=auc3,
            recall=float(fl3[f3 == 1].mean()) if (f3 == 1).any() else 0.0,
            false_alarm=float(fl3[f3 == 0].mean()) if (f3 == 0).any() else 0.0,
        ),
        submission_checks=checks,
        elapsed_sec=time.time() - t0,
    )
    (REPORTS / "v2_metrics.json").write_text(json.dumps(payload, indent=2, default=str))
    log(f"Done in {time.time()-t0:.1f}s")
    return 0 if checks["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
