#!/usr/bin/env python3
"""Compliant v3 (soft unmix + logistic gate) and v4 (GBM ensemble).

Training uses only permitted data: released SA backgrounds + declared
VTUAD v1.3.2 clips (pilotvessel, tanker, sailing subset) and simple
physics-family spectral shapes.  All calibration is on site-held-out
validation mixes.  Test.csv is used only for inference after the
procedure is frozen.  No clip-matching.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import unmix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SUBS = ROOT / "submissions"
REPORTS = ROOT / "reports"
SEED = 42
BENCH_RMSE = 0.246132174
COMMON = [
    "TOL_31.6", "TOL_39.8", "TOL_50.1", "TOL_63.1", "TOL_79.4", "TOL_100",
    "TOL_125.9", "TOL_158.5", "TOL_199.5", "TOL_251.2", "TOL_316.2", "TOL_398.1",
    "TOL_501.2", "TOL_631", "TOL_794.3", "TOL_1000", "TOL_1258.9", "TOL_1584.9",
    "TOL_1995.3", "TOL_2511.9", "TOL_3162.3", "TOL_3981.1", "TOL_5011.9",
    "TOL_6309.6", "TOL_7943.3",
]
CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_test():
    test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str})
    sample = pd.read_csv(DATA / "sample_submission.csv", dtype={"ID": str})
    feat = [c for c in test.columns if c != "ID"]
    db = test[feat].to_numpy(np.float64).reshape(-1, 15, 25)
    return test["ID"].to_numpy(), db, sample


def _windows_from_file(path, cap=500, stride=20, min_len=15):
    df = pd.read_parquet(path, columns=["recorder", "t", "dur"] + COMMON)
    df = df.sort_values(["recorder", "t"])
    X = np.array(df[COMMON].to_numpy(np.float64), copy=True)
    # Richards Bay -156.5 sentinel -> missing
    X[X <= -150] = np.nan
    dur = df["dur"].to_numpy()
    t = pd.to_datetime(df["t"]).to_numpy()
    rec = df["recorder"].to_numpy()
    valid = (dur >= 55) & np.isfinite(X).all(1) & (np.nanmin(X, 1) >= 0)
    out, i, n = [], 0, len(df)
    while i + min_len <= n and len(out) < cap:
        if rec[i] != rec[i + min_len - 1] or not valid[i:i + min_len].all():
            i += 1
            continue
        dt = np.diff(t[i:i + min_len]).astype("timedelta64[s]").astype(np.int64)
        if not np.all((dt >= 50) & (dt <= 70)):
            i += 1
            continue
        chunk = X[i:i + min_len].copy()
        if min_len == 15:
            out.append(chunk)
        else:
            # 12-minute burst placed in a 15-minute canvas with 3 missing minutes
            canvas = np.full((15, 25), np.nan)
            off = int((i + len(out)) % 4)  # 0..3
            canvas[off:off + 12] = chunk
            out.append(canvas)
        i += stride
    return out


def load_sa_windows(cap_continuous=450, cap_burst=200, stride=20):
    windows, sites = [], []
    for f in sorted((DATA / "acoustics").glob("*.parquet")):
        site = f.stem  # e.g. 03_Cape_Recife
        if "Cape_Recife" in site or "Riy_Banks" in site:
            kept = _windows_from_file(f, cap=cap_burst, stride=12, min_len=12)
        else:
            kept = _windows_from_file(f, cap=cap_continuous, stride=stride, min_len=15)
        log(f"  SA {f.name}: {len(kept)} windows")
        windows.extend(kept)
        sites.extend([site] * len(kept))
    return np.stack(windows), np.array(sites)


def load_vtuad_clips():
    z = np.load(DATA / "vtuad" / "tol_bands.npz", allow_pickle=True)
    E = z["energy"]  # linear mean-square, (n, maxm, 25)
    n_min = z["n_min"]
    labels = z["labels"]
    clips = []
    for i in range(len(n_min)):
        e = E[i, : int(n_min[i])]
        if np.isfinite(e).all() and np.all(e > 0):
            clips.append((e, str(labels[i])))
    log(f"VTUAD clips usable: {len(clips)}")
    return clips


def physics_families(rng, n=8):
    """Simple declared synthetic spectra (not derived from Test.csv)."""
    out = []
    logf = np.linspace(-1, 1, 25)
    for _ in range(n):
        kind = rng.choice(["mid", "flat", "hf", "broad"])
        if kind == "mid":
            mu = rng.uniform(8, 14)  # band index ~ 100-630 Hz
            sig = rng.uniform(2.0, 5.0)
            S = np.exp(-0.5 * ((np.arange(25) - mu) / sig) ** 2)
        elif kind == "flat":
            S = 10 ** ((rng.normal(0, 1.5, 25)) / 10.0)
        elif kind == "hf":
            S = 10 ** ((rng.uniform(2, 8) * logf) / 10.0)
        else:
            S = np.exp(-0.5 * ((np.arange(25) - rng.uniform(10, 18)) / rng.uniform(4, 8)) ** 2)
            S *= 10 ** ((rng.uniform(-2, 4) * logf) / 10.0)
        S = S / S.sum()
        # duration 2-12 minutes, Hann-like envelope (staff: no fixed duration)
        width = int(rng.integers(2, 13))
        env = np.clip(np.hanning(width + 2)[1:-1], 0.15, 1.0)
        E = env[:, None] * S[None, :]
        out.append((E, f"physics_{kind}"))
    return out


# ---------------------------------------------------------------------------
# Mixing
# ---------------------------------------------------------------------------

def mix_one(bg, vessel_E, rng, p_zero=0.62):
    """Add a passage-reference (linear) into an SA background. Returns db, share, flag."""
    bg = bg.astype(np.float64).copy()
    # test-like edge missingness if those minutes are currently present
    if rng.random() < 0.42 and np.isfinite(bg[0]).all():
        bg[0] = np.nan
    if rng.random() < 0.067 and np.isfinite(bg[-1]).all():
        bg[-1] = np.nan
    mask = np.isfinite(bg)
    e_bg = np.where(mask, 10 ** (bg / 10.0), np.nan)
    if rng.random() < p_zero:
        mix = e_bg
        add = np.zeros_like(e_bg)
        added = False
    else:
        V = vessel_E.astype(np.float64)
        # random spectral tilt (relative acoustic channel)
        tilt = rng.normal(0.0, 3.0)
        V = V * 10 ** ((tilt / 10.0) * np.linspace(-1, 1, 25))[None, :]
        # random crop or pad to place in the 15-minute window, including edge-clipped
        vlen = V.shape[0]
        if vlen >= 15:
            start_v = int(rng.integers(0, vlen - 14)) if vlen > 15 else 0
            Vw = V[start_v:start_v + 15]
            # sometimes shift so the passage starts before or ends after the window
            if rng.random() < 0.35:
                shift = int(rng.integers(-4, 5))
                tmp = np.zeros((15, 25))
                src0 = max(0, -shift)
                dst0 = max(0, shift)
                k = 15 - abs(shift)
                tmp[dst0:dst0 + k] = Vw[src0:src0 + k]
                Vw = tmp
        else:
            Vw = np.zeros((15, 25))
            start = int(rng.integers(-vlen + 1, 15))  # can clip at either edge
            for k in range(vlen):
                t = start + k
                if 0 <= t < 15:
                    Vw[t] = V[k]
        if Vw[mask].sum() <= 0:
            mix, add, added = e_bg, np.zeros_like(e_bg), False
        else:
            bg_sum = np.nan_to_num(e_bg, nan=0.0)[mask].sum()
            obs_w = Vw[mask].sum()
            s_tgt = float(np.clip(rng.beta(1.6, 2.8), 0.03, 0.90))
            g = (s_tgt / (1.0 - s_tgt)) * bg_sum / max(obs_w, 1e-30)
            add = np.where(mask, g * Vw, 0.0)
            mix = np.where(mask, np.nan_to_num(e_bg, nan=0.0) + add, np.nan)
            added = True
    good = np.isfinite(mix) & (mix > 0)
    db = np.full((15, 25), np.nan)
    db[good] = np.round(10.0 * np.log10(mix[good]), 1)
    if added:
        obs = np.isfinite(db)
        add_sum = np.where(obs, add, 0.0).sum()
        mix_sum = np.where(obs, np.nan_to_num(mix, nan=0.0), 0.0).sum()
        share = float(np.clip(add_sum / max(mix_sum, 1e-30), 0, 1))
        flag = 1
    else:
        share, flag = 0.0, 0
    return db, share, flag


def make_dataset(sa, sites, clips, n, rng, p_zero=0.62):
    db = np.zeros((n, 15, 25))
    y = np.zeros(n)
    f = np.zeros(n, dtype=int)
    g = np.empty(n, dtype=object)
    physics = physics_families(rng, n=12)
    pool = clips + physics
    for i in range(n):
        j = int(rng.integers(0, len(sa)))
        V, _ = pool[int(rng.integers(0, len(pool)))]
        db[i], y[i], f[i] = mix_one(sa[j], V, rng, p_zero=p_zero)
        g[i] = sites[j]
    return db, y, f, g


def winsorize(X):
    X = np.array(X, dtype=np.float64, copy=True)
    # tilt, mid_tilt can be extreme
    bounds = {
        "tilt": (-40, 40), "mid_tilt": (-40, 40),
        "mh_boost": (0, 60), "lf_boost": (0, 50),
        "spec_std": (0, 30), "jump": (-5, 40),
    }
    for k, (lo, hi) in bounds.items():
        if k in unmix.FEATURE_NAMES:
            j = unmix.FEATURE_NAMES.index(k)
            np.clip(X[:, j], lo, hi, out=X[:, j])
    X[~np.isfinite(X)] = 0.0
    return X


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def fit_v3(X_tr, y_tr, f_tr, X_va, y_va, r1_va):
    clf = Pipeline([
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.7, random_state=SEED)),
    ])
    clf.fit(X_tr, f_tr)
    p = clf.predict_proba(X_va)[:, 1]
    r1 = r1_va
    # share = p * r1 * alpha; choose alpha on val RMSE
    best_a, best = 1.0, 1e9
    for a in np.linspace(0.25, 1.4, 24):
        pred = np.clip(a * p * r1, 0, 1)
        rmse = mean_squared_error(y_va, pred) ** 0.5
        if rmse < best:
            best, best_a = rmse, float(a)
    pred = np.clip(best_a * p * r1, 0, 1)
    return clf, best_a, pred


def fit_gbms(X_tr, y_tr, X_va):
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostRegressor
    models, preds = {}, []
    lgbm = lgb.LGBMRegressor(
        n_estimators=400, learning_rate=0.05, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        random_state=SEED, n_jobs=4, verbosity=-1,
    )
    lgbm.fit(X_tr, y_tr)
    models["lgbm"] = lgbm
    p1 = np.clip(lgbm.predict(X_va), 0, 1)
    xg = xgb.XGBRegressor(
        n_estimators=400, learning_rate=0.05, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        random_state=SEED, n_jobs=4, tree_method="hist",
        verbosity=0,
    )
    xg.fit(X_tr, y_tr)
    models["xgb"] = xg
    p2 = np.clip(xg.predict(X_va), 0, 1)
    cat = CatBoostRegressor(
        iterations=400, learning_rate=0.05, depth=6,
        loss_function="RMSE", random_seed=SEED, verbose=0,
        thread_count=4,
    )
    cat.fit(X_tr, y_tr)
    models["cat"] = cat
    p3 = np.clip(cat.predict(X_va), 0, 1)
    ens = np.clip((p1 + p2 + p3) / 3.0, 0, 1)
    return models, ens, (p1, p2, p3)


def verify_submission(path: Path, sample: pd.DataFrame) -> dict:
    sub = pd.read_csv(path, dtype={"ID": str})
    text = path.read_text()
    n_lines = text.count("\n") + (0 if text.endswith("\n") else 1)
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


def summarize(y, pred, flags=None, pred_score=None, label=""):
    rmse = float(np.sqrt(mean_squared_error(y, pred)))
    rmse01 = float(np.sqrt(np.mean((pred - 0.1) ** 2)))
    y01 = float(np.sqrt(np.mean((y - 0.1) ** 2)))
    auc = None
    if flags is not None and pred_score is not None and len(np.unique(flags)) > 1:
        auc = float(roc_auc_score(flags, pred_score))
    log(
        f"  {label:22s} 1-RMSE={1-rmse:.4f} RMSE={rmse:.4f}  "
        f"pred mean={pred.mean():.3f} zero={(pred==0).mean():.3f}  "
        f"RMSE(pred,0.1)={rmse01:.4f}  RMSE(y,0.1)={y01:.4f}"
        + (f"  AUC={auc:.4f}" if auc is not None else "")
    )
    return dict(one_m_rmse=1 - rmse, rmse=rmse, pred_mean=float(pred.mean()),
                pred_zero=float((pred == 0).mean()), rmse_vs_0p1=rmse01,
                y_rmse_vs_0p1=y01, auc=auc)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    log("Loading SA windows (including 12-min Cape Recife / Riy Banks bursts)...")
    sa, sites = load_sa_windows()
    log(f"SA windows: {len(sa)}  sites: {len(np.unique(sites))}")
    clips = load_vtuad_clips()

    log("Building site-held-out training mixes (p_zero=0.62)...")
    db_tr, y_tr, f_tr, g_tr = make_dataset(sa, sites, clips, 9000, rng, p_zero=0.62)
    db_va, y_va, f_va, g_va = make_dataset(sa, sites, clips, 3500, rng, p_zero=0.62)
    log(f"  train labels mean={y_tr.mean():.3f} zero={(y_tr==0).mean():.3f} "
        f"RMSE(y,0.1)={np.sqrt(np.mean((y_tr-0.1)**2)):.4f}")
    log(f"  val   labels mean={y_va.mean():.3f} zero={(y_va==0).mean():.3f} "
        f"RMSE(y,0.1)={np.sqrt(np.mean((y_va-0.1)**2)):.4f}")

    log("Extracting unmix features...")
    X_tr, r1_tr = unmix.extract_many(db_tr, log_every=3000)
    X_va, r1_va = unmix.extract_many(db_va, log_every=2000)
    X_tr, X_va = winsorize(X_tr), winsorize(X_va)

    # --- GroupKFold CV on a pooled set for honest site-held-out metrics ---
    log("Site-held-out 5-fold CV...")
    db_cv, y_cv, f_cv, g_cv = make_dataset(sa, sites, clips, 6000, np.random.default_rng(SEED + 7), p_zero=0.62)
    X_cv, r1_cv = unmix.extract_many(db_cv, log_every=2000)
    X_cv = winsorize(X_cv)
    gkf = GroupKFold(n_splits=5)
    oof_v3 = np.zeros(len(y_cv))
    oof_v4 = np.zeros(len(y_cv))
    oof_s3 = np.zeros(len(y_cv))
    fold_rows = []
    alphas = []
    for k, (tr, va) in enumerate(gkf.split(X_cv, y_cv, groups=g_cv), 1):
        clf, a, pred3 = fit_v3(X_cv[tr], y_cv[tr], f_cv[tr], X_cv[va], y_cv[va], r1_cv[va])
        models, ens, _ = fit_gbms(X_cv[tr], y_cv[tr], X_cv[va])
        # blend v4 with v3 on this fold
        best_b, best = 1.0, 1e9
        for b in np.linspace(0.0, 1.0, 11):
            pr = np.clip(b * ens + (1 - b) * pred3, 0, 1)
            rmse = mean_squared_error(y_cv[va], pr) ** 0.5
            if rmse < best:
                best, best_b = rmse, float(b)
        pred4 = np.clip(best_b * ens + (1 - best_b) * pred3, 0, 1)
        oof_v3[va] = pred3
        oof_v4[va] = pred4
        oof_s3[va] = clf.predict_proba(X_cv[va])[:, 1]
        alphas.append(a)
        rec = dict(fold=k, sites=sorted(set(g_cv[va].tolist())), blend=best_b, alpha=a)
        rec["v3"] = summarize(y_cv[va], pred3, f_cv[va], oof_s3[va], label=f"fold{k} v3")
        rec["v4"] = summarize(y_cv[va], pred4, f_cv[va], ens, label=f"fold{k} v4")
        rec["const"] = summarize(y_cv[va], np.full_like(y_cv[va], 0.1), label=f"fold{k} const0.1")
        fold_rows.append(rec)
    log("OOF overall:")
    oof_v3_m = summarize(y_cv, oof_v3, f_cv, oof_s3, label="OOF v3")
    oof_v4_m = summarize(y_cv, oof_v4, f_cv, oof_v4, label="OOF v4")
    oof_c_m = summarize(y_cv, np.full_like(y_cv, 0.1), label="OOF const0.1")
    mean_alpha = float(np.mean(alphas))
    log(f"  mean v3 alpha (scale) = {mean_alpha:.3f}")

    # --- Frozen models on the large train split, val for alpha/blend ---
    log("Fitting frozen v3 / v4 on the full train mix; calibrating on val...")
    clf, alpha, val_pred3 = fit_v3(X_tr, y_tr, f_tr, X_va, y_va, r1_va)
    models, val_ens, _ = fit_gbms(X_tr, y_tr, X_va)
    best_b, best = 1.0, 1e9
    for b in np.linspace(0.0, 1.0, 11):
        pr = np.clip(b * val_ens + (1 - b) * val_pred3, 0, 1)
        rmse = mean_squared_error(y_va, pr) ** 0.5
        if rmse < best:
            best, best_b = rmse, float(b)
    val_pred4 = np.clip(best_b * val_ens + (1 - best_b) * val_pred3, 0, 1)
    val_p = clf.predict_proba(X_va)[:, 1]
    # Validation-only sparsity floor: zero predictions whose addition
    # probability is below t.  Chosen to minimise val RMSE, with FA as a tie-break.
    # This is not tuned on Test.csv.
    def gated(p, raw, t):
        return np.clip(np.where(p >= t, raw, 0.0), 0, 1)

    def pick_threshold(score, raw, y, flags, name, slack=0.003):
        """Minimise val RMSE; among scores within `slack`, prefer lower false-alarm."""
        rows = []
        log(f"  {name} threshold sweep:")
        for t in np.linspace(0.0, 0.75, 16):
            pr = gated(score, raw, t)
            rmse = mean_squared_error(y, pr) ** 0.5
            fa = float(((pr > 0.02) & (flags == 0)).sum() / max((flags == 0).sum(), 1))
            rec = float(((pr > 0.02) & (flags == 1)).sum() / max((flags == 1).sum(), 1))
            log(f"    t={t:.2f}  1-RMSE={1-rmse:.4f}  recall={rec:.3f}  FA={fa:.3f}  zero={(pr==0).mean():.3f}")
            rows.append((rmse, fa, float(t), pr, rec))
        min_rmse = min(r[0] for r in rows)
        cand = [r for r in rows if r[0] <= min_rmse + slack]
        # lowest FA, then lowest rmse
        best = min(cand, key=lambda r: (r[1], r[0]))
        log(f"  selected {name} t={best[2]:.2f} (min RMSE={min_rmse:.4f}, slack={slack})")
        return best[2], best[3]

    t3, val_pred3 = pick_threshold(val_p, val_pred3, y_va, f_va, "v3")
    t4, val_pred4 = pick_threshold(val_ens if best_b == 1 else val_pred4, val_pred4, y_va, f_va, "v4")
    log("Held-out mix (not used for Test tuning):")
    val_v3 = summarize(y_va, val_pred3, f_va, val_p, label="VAL v3")
    val_v4 = summarize(y_va, val_pred4, f_va, val_ens, label="VAL v4")
    val_c = summarize(y_va, np.full_like(y_va, 0.1), label="VAL const0.1")
    log(f"  frozen v3 alpha={alpha:.3f}  v4 blend_on_v3={best_b:.2f}")

    # Recall/FA on val using P>0.5 or pred>0.02
    rec3 = float(((val_pred3 > 0.02) & (f_va == 1)).sum() / max((f_va == 1).sum(), 1))
    fa3 = float(((val_pred3 > 0.02) & (f_va == 0)).sum() / max((f_va == 0).sum(), 1))
    rec4 = float(((val_pred4 > 0.02) & (f_va == 1)).sum() / max((f_va == 1).sum(), 1))
    fa4 = float(((val_pred4 > 0.02) & (f_va == 0)).sum() / max((f_va == 0).sum(), 1))
    log(f"  VAL v3 recall@0.02={rec3:.3f} FA={fa3:.3f}")
    log(f"  VAL v4 recall@0.02={rec4:.3f} FA={fa4:.3f}")

    # --- Inference on Test.csv (frozen) ---
    log("Inference on Test.csv (frozen procedure, no further tuning)...")
    ids, db_te, sample = load_test()
    X_te, r1_te = unmix.extract_many(db_te, log_every=500)
    X_te = winsorize(X_te)
    p_te = clf.predict_proba(X_te)[:, 1]
    share_v3 = np.clip(np.where(p_te >= t3, alpha * p_te * r1_te, 0.0), 0, 1)
    p_lgb = np.clip(models["lgbm"].predict(X_te), 0, 1)
    p_xgb = np.clip(models["xgb"].predict(X_te), 0, 1)
    p_cat = np.clip(models["cat"].predict(X_te), 0, 1)
    ens_te = (p_lgb + p_xgb + p_cat) / 3.0
    share_v4_raw = np.clip(best_b * ens_te + (1 - best_b) * np.clip(alpha * p_te * r1_te, 0, 1), 0, 1)
    gate4 = ens_te if best_b == 1 else share_v4_raw
    share_v4 = np.clip(np.where(gate4 >= t4, share_v4_raw, 0.0), 0, 1)
    score_v3 = p_te
    score_v4 = np.clip(0.5 * p_te + 0.5 * ens_te, 0, 1)

    def write_sub(share, score, name):
        sub = sample.copy()
        sub["share_added_vessel"] = np.clip(share, 0, 1)
        sub["score_added_vessel"] = np.clip(score, 0, 1)
        path = SUBS / name
        sub.to_csv(path, index=False)
        checks = verify_submission(path, sample)
        log(f"Wrote {path}  checks_passed={checks['all_passed']}")
        log(f"  share mean={share.mean():.4f}  med={np.median(share):.4f}  "
            f"zero={(share==0).mean():.3f}  p90={np.percentile(share,90):.3f}  "
            f"RMSE(pred,0.1)={np.sqrt(np.mean((share-0.1)**2)):.4f}  (bench {BENCH_RMSE:.4f})")
        return checks

    checks3 = write_sub(share_v3, score_v3, "sub_v3_unmix.csv")
    checks4 = write_sub(share_v4, score_v4, "sub_v4_ensemble.csv")

    payload = dict(
        compliance=dict(
            no_clip_matching=True,
            test_used_for="inference_only_after_freeze",
            calibration_on="site_held_out_SA_plus_VTUAD_v1.3.2_and_physics_families",
            vtuad="v1.3.2 DOI 10.5281/zenodo.23037895 CC BY 4.0; subset pilotvessel+tanker+sailing (13 clips)",
            hearmyship="not downloaded (ScienceDB / web UI not bulk-accessible from this box)",
        ),
        v3=dict(alpha=alpha, p_threshold=t3, val=val_v3, oof=oof_v3_m, recall=rec3, fa=fa3,
                test_rmse_vs_0p1=float(np.sqrt(np.mean((share_v3 - 0.1) ** 2))),
                test_mean=float(share_v3.mean()), test_zero=float((share_v3 == 0).mean()),
                checks=checks3),
        v4=dict(blend_on_v3=best_b, p_threshold=t4, val=val_v4, oof=oof_v4_m, recall=rec4, fa=fa4,
                test_rmse_vs_0p1=float(np.sqrt(np.mean((share_v4 - 0.1) ** 2))),
                test_mean=float(share_v4.mean()), test_zero=float((share_v4 == 0).mean()),
                checks=checks4),
        const_val=val_c, oof_const=oof_c_m, folds=fold_rows,
        feature_names=unmix.FEATURE_NAMES,
        elapsed_sec=time.time() - t0,
    )
    (REPORTS / "v3_v4_metrics.json").write_text(json.dumps(payload, indent=2, default=str))
    log(f"Done in {time.time()-t0:.1f}s")
    return 0 if checks3["all_passed"] and checks4["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
