#!/usr/bin/env python3
"""Underwater Vessel Noise — reproducible v1 training and submission.

Formulation (matches the starter / official evaluation text):
  There is no labelled Train.csv. Test windows are real South African
  backgrounds plus a controlled vessel-passage addition (sometimes none).
  share_added_vessel = sum(added linear energy) / sum(mixture linear energy)
  over observed minute-band cells, in [0, 1]. Leaderboard is 1 - RMSE.
  score_added_vessel is diagnostic ROC AUC only.

  We build synthetic mixtures from the unlabelled SA data (linear-energy
  mix, held-out sites in CV, no test leakage) and train a physics-inspired
  estimator plus LightGBM.

Do not upload from this script.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SUBS = ROOT / "submissions"
REPORTS = ROOT / "reports"
SEED = 42
N_MIN, N_BAND = 15, 25

TEST_BANDS = [
    "31.6", "39.8", "50.1", "63.1", "79.4", "100", "125.9", "158.5",
    "199.5", "251.2", "316.2", "398.1", "501.2", "631", "794.3", "1000",
    "1258.9", "1584.9", "1995.3", "2511.9", "3162.3", "3981.1", "5011.9",
    "6309.6", "7943.3",
]
COMMON = [f"TOL_{b}" for b in TEST_BANDS]

# Shipping-relevant mid bands ~50–1000 Hz (indices into the 25)
MID = slice(2, 16)
LOW = slice(0, 2)
HIGH = slice(16, 25)


def log(msg: str) -> None:
    print(msg, flush=True)


def db_to_lin(db: np.ndarray) -> np.ndarray:
    out = np.full(db.shape, np.nan, dtype=np.float64)
    good = np.isfinite(db)
    out[good] = np.power(10.0, db[good] / 10.0)
    return out


def parse_test_cube(test: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    feat = [c for c in test.columns if c != "ID"]
    if len(feat) != N_MIN * N_BAND:
        raise RuntimeError(f"expected 375 acoustic columns, got {len(feat)}")
    expected = [f"m{m:02d}_TOL_{b}" for m in range(1, N_MIN + 1) for b in TEST_BANDS]
    # CSV may write 100.0 as 100; accept either by parsing
    parsed = []
    for c in feat:
        if not c.startswith("m") or "_TOL_" not in c:
            raise RuntimeError(f"unexpected column {c}")
        mpart, bpart = c.split("_TOL_", 1)
        parsed.append((int(mpart[1:]), bpart))
    minutes = [p[0] for p in parsed]
    bands = [p[1] for p in parsed]
    if minutes != [m for m in range(1, 16) for _ in range(25)]:
        raise RuntimeError("Test columns are not in minute-major order")
    # band strings should match TEST_BANDS per minute
    for m in range(15):
        got = bands[m * 25 : (m + 1) * 25]
        if got != TEST_BANDS:
            # try stripping .0
            got_n = [g[:-2] if g.endswith(".0") else g for g in got]
            if got_n != TEST_BANDS:
                raise RuntimeError(f"band order/names mismatch at minute {m+1}: {got}")
    cube = test[feat].to_numpy(np.float64).reshape(-1, N_MIN, N_BAND)
    return cube, feat


def extract_site_windows(
    path: Path,
    stride: int,
    cap: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, str]:
    cols = ["site", "recorder", "t", "dur"] + COMMON
    df = pd.read_parquet(path, columns=cols)
    site = str(df["site"].iloc[0])
    df = df.sort_values(["recorder", "t"], kind="mergesort").reset_index(drop=True)
    chunks: list[np.ndarray] = []
    for _, g in df.groupby("recorder", sort=False):
        g = g.sort_values("t", kind="mergesort")
        t = pd.to_datetime(g["t"]).to_numpy()
        X = g[COMMON].to_numpy(np.float64)
        dur = g["dur"].to_numpy(np.float64)
        valid = (
            np.isfinite(dur)
            & (dur >= 55.0)
            & np.isfinite(X).all(axis=1)
            & (np.nanmin(X, axis=1) >= 0.0)  # drop -156.5 sentinel / negatives
        )
        if len(g) < N_MIN:
            continue
        dt = np.diff(t).astype("timedelta64[s]").astype(np.int64)
        consec = (dt >= 50) & (dt <= 70)
        n = len(g)
        i = 0
        while i + N_MIN <= n:
            if valid[i : i + N_MIN].all() and consec[i : i + N_MIN - 1].all():
                chunks.append(X[i : i + N_MIN].astype(np.float32, copy=True))
                i += stride
            else:
                i += 1
    if not chunks:
        log(f"  WARNING: no windows from {path.name}")
        return np.zeros((0, N_MIN, N_BAND), np.float32), site
    arr = np.stack(chunks, axis=0)
    if cap and len(arr) > cap:
        idx = np.linspace(0, len(arr) - 1, cap).round().astype(int)
        idx = np.unique(idx)
        arr = arr[idx]
    log(f"  {site}: extracted {len(chunks)} windows, kept {len(arr)} (stride={stride})")
    return arr, site


def load_all_windows(rng: np.random.Generator) -> tuple[list[np.ndarray], list[str], list[int]]:
    files = sorted((DATA / "acoustics").glob("*.parquet"))
    # Smaller sites: denser stride. Huge sites: cap and coarser stride.
    stride_cap = {
        "01_Richards_Bay.parquet": (20, 6000),
        "05_St_Croix_Island.parquet": (15, 4000),
        "07_St_Francis.parquet": (15, 3500),
        "13_Saldhana_Bay.parquet": (12, 3000),
        "09_Fish_Hoek.parquet": (8, 2500),
        "04_Bird_Island.parquet": (8, 2500),
        "02_Durban.parquet": (8, 2500),
        "03_Cape_Recife.parquet": (5, 2000),
        "06_Riy_Banks.parquet": (5, 2000),
        "10_Sea_Point.parquet": (5, 2000),
    }
    arrays, sites, counts = [], [], []
    for f in files:
        stride, cap = stride_cap.get(f.name, (10, 2500))
        arr, site = extract_site_windows(f, stride=stride, cap=cap, rng=rng)
        if len(arr):
            arrays.append(arr)
            sites.append(site)
            counts.append(len(arr))
    log(f"Total windows: {sum(counts)} across {len(sites)} sites")
    return arrays, sites, counts


def inject_missing(db: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mimic Test missingness: mostly minute 1 (41.6%) and minute 15 (6.7%)."""
    out = db.copy()
    n = len(out)
    drop_first = rng.random(n) < 0.42
    drop_last = rng.random(n) < 0.067
    out[drop_first, 0, :] = np.nan
    out[drop_last, -1, :] = np.nan
    return out


def make_mixtures(
    pools: dict[str, np.ndarray],
    n_samples: int,
    rng: np.random.Generator,
    p_zero: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic mixtures from the given site pools only.

    Returns db_mix (n,15,25), share (n,), added_flag (n,), site_ids (n,)
    """
    site_names = [s for s, a in pools.items() if len(a) >= 2]
    if not site_names:
        raise RuntimeError("not enough windows to mix")
    weights = np.array([len(pools[s]) for s in site_names], dtype=np.float64)
    weights /= weights.sum()

    db_mix = np.full((n_samples, N_MIN, N_BAND), np.nan, np.float64)
    mix_lin = np.zeros((n_samples, N_MIN, N_BAND), np.float64)
    add_lin = np.zeros((n_samples, N_MIN, N_BAND), np.float64)
    flag = np.zeros(n_samples, np.int8)
    site_ids = np.empty(n_samples, object)

    for i in range(n_samples):
        bg_site = rng.choice(site_names, p=weights)
        bg_pool = pools[bg_site]
        bg_idx = int(rng.integers(0, len(bg_pool)))
        bg = bg_pool[bg_idx].astype(np.float64)
        site_ids[i] = bg_site
        e_bg = db_to_lin(bg)

        if rng.random() < p_zero:
            mix_e = e_bg
            add_e = np.zeros_like(e_bg)
            added = False
        else:
            # source from a different window; prefer another site when possible
            other = [s for s in site_names if s != bg_site and len(pools[s]) >= 1]
            src_site = rng.choice(other) if other and rng.random() < 0.75 else bg_site
            src_pool = pools[src_site]
            src_idx = int(rng.integers(0, len(src_pool)))
            if src_site == bg_site:
                for _ in range(5):
                    if src_idx != bg_idx:
                        break
                    src_idx = int(rng.integers(0, len(src_pool)))
            src = src_pool[src_idx].astype(np.float64)
            e_src = db_to_lin(src)

            # passage occupies a contiguous block of minutes (3–15)
            width = int(rng.integers(3, 16))
            start = int(rng.integers(0, N_MIN - width + 1))
            mask = np.zeros((N_MIN, 1), np.float64)
            # raised-cosine-ish envelope so edges are softer than a box
            env = np.hanning(width + 2)[1:-1]
            env = np.clip(env, 0.15, 1.0)
            mask[start : start + width, 0] = env

            # target energy fraction, with more mass on modest shares
            s = float(np.clip(rng.beta(2.0, 4.0), 0.02, 0.90))
            # energy on the masked source / background cells
            src_w = e_src * mask
            # if source has nans, treat as 0 contribution there
            src_w = np.nan_to_num(src_w, nan=0.0)
            bg_w = np.nan_to_num(e_bg, nan=0.0)
            src_sum = src_w.sum()
            bg_sum = bg_w.sum()
            if src_sum <= 0 or bg_sum <= 0:
                mix_e = e_bg
                add_e = np.zeros_like(e_bg)
                added = False
            else:
                # share s = add/(bg+add) => add = s/(1-s)*bg  (over observed later)
                g = (s / (1.0 - s)) * bg_sum / src_sum
                add_e = g * src_w
                mix_e = bg_w + add_e
                # restore nans where background was missing
                mix_e = np.where(np.isfinite(e_bg), mix_e, np.nan)
                added = True

        # dB of mixture (missingness is applied after the loop, then share is
        # recomputed from stored linear energies so the label matches 1-RMSE).
        good = np.isfinite(mix_e) & (mix_e > 0)
        db = np.full_like(mix_e, np.nan)
        db[good] = 10.0 * np.log10(mix_e[good])
        db_mix[i] = db
        mix_lin[i] = mix_e
        add_lin[i] = add_e
        flag[i] = 1 if added else 0
        site_ids[i] = bg_site

    db_mix = inject_missing(db_mix, rng)
    obs = np.isfinite(db_mix)
    add_sum = np.where(obs, np.nan_to_num(add_lin, nan=0.0), 0.0).sum(axis=(1, 2))
    mix_sum = np.where(obs, np.nan_to_num(mix_lin, nan=0.0), 0.0).sum(axis=(1, 2))
    share = np.where(flag.astype(bool), add_sum / np.maximum(mix_sum, 1e-30), 0.0)
    share = np.clip(share, 0.0, 1.0)
    return db_mix, share, flag, site_ids


def physics_share(db: np.ndarray, q: float) -> np.ndarray:
    """Unsupervised energy-floor estimator. db: (n,15,25)."""
    e = db_to_lin(db)
    # nanquantile over minutes, per band
    floor = np.nanquantile(e, q, axis=1, keepdims=True)
    add = np.clip(e - floor, 0.0, None)
    mask = np.isfinite(db)
    add = np.where(mask, np.nan_to_num(add, nan=0.0), 0.0)
    tot = np.where(mask, np.nan_to_num(e, nan=0.0), 0.0)
    den = tot.sum(axis=(1, 2))
    num = add.sum(axis=(1, 2))
    return num / np.maximum(den, 1e-30)


def physics_share_quiet_minutes(db: np.ndarray, k: int = 4) -> np.ndarray:
    """Floor = mean of the k quietest complete minutes (by total linear energy)."""
    e = db_to_lin(db)
    n = len(db)
    minute_e = np.nansum(e, axis=2)  # (n,15)
    complete = np.isfinite(db).all(axis=2)
    # rank only complete minutes
    order = np.argsort(np.where(complete, minute_e, np.inf), axis=1)
    shares = np.zeros(n, np.float64)
    for i in range(n):
        mins = [int(j) for j in order[i] if complete[i, j]]
        if not mins:
            continue
        use = mins[: max(1, min(k, len(mins)))]
        floor = np.nanmean(e[i, use, :], axis=0)  # (25,)
        add = np.clip(e[i] - floor[None, :], 0.0, None)
        mask = np.isfinite(db[i])
        num = np.where(mask, np.nan_to_num(add, nan=0.0), 0.0).sum()
        den = np.where(mask, np.nan_to_num(e[i], nan=0.0), 0.0).sum()
        shares[i] = num / max(den, 1e-30)
    return shares


def extract_features(db: np.ndarray) -> tuple[np.ndarray, list[str]]:
    n = len(db)
    e = db_to_lin(db)
    mask = np.isfinite(db)
    e0 = np.where(mask, np.nan_to_num(e, nan=0.0), 0.0)
    minute_e = e0.sum(axis=2)
    band_e = e0.sum(axis=1)
    tot = e0.sum(axis=(1, 2))
    tot = np.maximum(tot, 1e-30)
    complete = mask.all(axis=2)
    n_complete = complete.sum(axis=1).astype(np.float64)

    feats: list[np.ndarray] = []
    names: list[str] = []

    def add(name: str, x: np.ndarray) -> None:
        names.append(name)
        feats.append(np.asarray(x, dtype=np.float64).reshape(n))

    add("n_complete", n_complete)
    add("miss_m01", (~mask[:, 0, :]).any(axis=1).astype(np.float64))
    add("miss_m15", (~mask[:, -1, :]).any(axis=1).astype(np.float64))
    add("miss_frac", 1.0 - mask.mean(axis=(1, 2)))

    # physics estimators
    for q in (0.10, 0.20, 0.30, 0.40, 0.50):
        add(f"phys_q{int(q*100):02d}", physics_share(db, q))
    add("phys_quiet4", physics_share_quiet_minutes(db, 4))
    add("phys_quiet2", physics_share_quiet_minutes(db, 2))

    # mid-band-only physics (shipping band)
    mid = db.copy()
    # zero-out low/high by nan for floor calc: actually mask them as missing so they
    # don't enter the ratio
    mid[:, :, LOW] = np.nan
    mid[:, :, HIGH] = np.nan
    add("phys_mid_q20", physics_share(mid, 0.20))
    add("phys_mid_q30", physics_share(mid, 0.30))
    add("phys_mid_quiet4", physics_share_quiet_minutes(mid, 4))

    # temporal contrast
    med = np.where(complete, minute_e, np.nan)
    med_v = np.nanmedian(med, axis=1)
    p20 = np.nanpercentile(np.where(complete, minute_e, np.nan), 20, axis=1)
    peak = np.nanmax(np.where(complete, minute_e, np.nan), axis=1)
    add("peak_over_median", peak / np.maximum(med_v, 1e-30))
    add("peak_over_p20", peak / np.maximum(p20, 1e-30))
    add("log_peak_over_median", np.log10(np.maximum(peak / np.maximum(med_v, 1e-30), 1e-30)))
    # relative minute energies
    rel = minute_e / tot[:, None]
    for m in range(N_MIN):
        add(f"rel_min_{m+1:02d}", rel[:, m])
    # argmax minute (0 if none complete)
    tmp = np.where(complete, minute_e, -np.inf)
    add("argmax_minute", np.argmax(tmp, axis=1).astype(np.float64))
    # minutes above 2x / 4x median
    add("n_gt_2med", ((minute_e > 2.0 * med_v[:, None]) & complete).sum(axis=1))
    add("n_gt_4med", ((minute_e > 4.0 * med_v[:, None]) & complete).sum(axis=1))
    # temporal smoothness of log energy
    logm = np.log10(np.maximum(minute_e, 1e-30))
    d1 = np.diff(logm, axis=1)
    add("temp_absdiff_mean", np.nanmean(np.abs(d1), axis=1))
    add("temp_absdiff_max", np.nanmax(np.abs(d1), axis=1))

    # spectral shape (calibration-invariant fractions)
    add("frac_low", band_e[:, LOW].sum(axis=1) / tot)
    add("frac_mid", band_e[:, MID].sum(axis=1) / tot)
    add("frac_high", band_e[:, HIGH].sum(axis=1) / tot)
    centres = 10.0 ** (1.5 + 0.1 * np.arange(25))
    add("centroid_hz", (band_e * centres[None, :]).sum(axis=1) / tot)

    # excess spectrum vs quiet floor (q20), then mid/high fractions of excess
    floor = np.nanquantile(e, 0.20, axis=1)
    excess = np.clip(e0 - np.nan_to_num(floor[:, None, :], nan=0.0), 0.0, None)
    excess = np.where(mask, excess, 0.0)
    ex_sum = np.maximum(excess.sum(axis=(1, 2)), 1e-30)
    add("excess_frac_low", excess[:, :, LOW].sum(axis=(1, 2)) / ex_sum)
    add("excess_frac_mid", excess[:, :, MID].sum(axis=(1, 2)) / ex_sum)
    add("excess_frac_high", excess[:, :, HIGH].sum(axis=(1, 2)) / ex_sum)

    # intra-window dB spread on finite cells
    add("db_p90_p10", np.nanpercentile(db, 90, axis=(1, 2)) - np.nanpercentile(db, 10, axis=(1, 2)))
    add("db_std", np.nanstd(db, axis=(1, 2)))
    add("db_median", np.nanmedian(db, axis=(1, 2)))

    # band-wise peak/median (selected bands: 63, 125, 251, 501, 1000, 2512)
    pick = [3, 6, 9, 12, 15, 19]
    for b in pick:
        bm = e0[:, :, b]
        medb = np.nanmedian(np.where(mask[:, :, b], bm, np.nan), axis=1)
        peakb = np.nanmax(np.where(mask[:, :, b], bm, np.nan), axis=1)
        add(f"band{b}_peak_med", peakb / np.maximum(medb, 1e-30))

    X = np.column_stack(feats)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, names


def metrics_reg(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    pred = np.clip(y_pred, 0.0, 1.0)
    rmse = float(np.sqrt(mean_squared_error(y_true, pred)))
    return {"rmse": rmse, "one_minus_rmse": 1.0 - rmse}


def metrics_auc(y_flag: np.ndarray, score: np.ndarray) -> float | None:
    if len(np.unique(y_flag)) < 2:
        return None
    return float(roc_auc_score(y_flag, score))


def train_lgbm_reg(X_tr, y_tr, X_va, y_va, seed: int) -> lgb.Booster:
    dtr = lgb.Dataset(X_tr, y_tr)
    dva = lgb.Dataset(X_va, y_va, reference=dtr)
    params = dict(
        objective="rmse",
        metric="rmse",
        learning_rate=0.05,
        num_leaves=31,
        min_data_in_leaf=40,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        verbosity=-1,
        seed=seed,
        num_threads=8,
        max_depth=-1,
    )
    model = lgb.train(
        params,
        dtr,
        num_boost_round=600,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    return model


def train_lgbm_clf(X_tr, y_tr, X_va, y_va, seed: int) -> lgb.Booster:
    dtr = lgb.Dataset(X_tr, y_tr)
    dva = lgb.Dataset(X_va, y_va, reference=dtr)
    params = dict(
        objective="binary",
        metric="auc",
        learning_rate=0.05,
        num_leaves=31,
        min_data_in_leaf=40,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        verbosity=-1,
        seed=seed,
        num_threads=8,
        is_unbalance=True,
    )
    model = lgb.train(
        params,
        dtr,
        num_boost_round=400,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    return model


def verify_submission(path: Path, sample: pd.DataFrame) -> dict:
    sub = pd.read_csv(path, dtype={"ID": str})
    checks = {}
    checks["columns"] = sub.columns.tolist() == ["ID", "share_added_vessel", "score_added_vessel"]
    checks["n_rows"] = len(sub) == 1500
    # header + 1500 data lines; file may or may not have trailing newline
    text = path.read_text()
    n_lines = text.count("\n")
    if text.endswith("\n"):
        checks["n_lines"] = n_lines == 1501
        checks["n_lines_detail"] = n_lines
    else:
        checks["n_lines"] = (n_lines + 1) == 1501
        checks["n_lines_detail"] = n_lines + 1
    checks["id_unique"] = bool(sub["ID"].is_unique)
    checks["id_order"] = sub["ID"].tolist() == sample["ID"].tolist()
    vals = sub[["share_added_vessel", "score_added_vessel"]].to_numpy(np.float64)
    checks["finite"] = bool(np.isfinite(vals).all())
    checks["in_unit_interval"] = bool(((vals >= 0) & (vals <= 1)).all())
    checks["no_nan_pandas"] = bool(not sub.isna().any().any())
    desc = {}
    for c in ["share_added_vessel", "score_added_vessel"]:
        s = sub[c]
        desc[c] = {
            "mean": float(s.mean()),
            "std": float(s.std()),
            "min": float(s.min()),
            "p01": float(s.quantile(0.01)),
            "p05": float(s.quantile(0.05)),
            "p25": float(s.quantile(0.25)),
            "p50": float(s.quantile(0.50)),
            "p75": float(s.quantile(0.75)),
            "p95": float(s.quantile(0.95)),
            "p99": float(s.quantile(0.99)),
            "max": float(s.max()),
        }
    checks["distribution"] = desc
    checks["all_passed"] = all(
        checks[k] for k in [
            "columns", "n_rows", "n_lines", "id_unique", "id_order",
            "finite", "in_unit_interval", "no_nan_pandas",
        ]
    )
    return checks


def main() -> int:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    SUBS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    log("Loading SA windows...")
    arrays, sites, counts = load_all_windows(rng)
    pools = {s: a for s, a in zip(sites, arrays)}

    # CV by site (5 folds, 2 sites each when 10 sites)
    site_names = sites
    n_splits = min(5, len(site_names))
    groups_for_sites = np.arange(len(site_names))

    # We'll generate mixtures *inside* each fold from the fold's pools
    N_TR = 12000
    N_VA = 4000

    fold_rows = []
    oof_store = []

    log(f"\nRunning {n_splits}-fold GroupKFold by site...")
    # Manual leave-groups-out so we can regenerate mixtures without leakage
    gkf = GroupKFold(n_splits=n_splits)
    dummy = np.arange(len(site_names))
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(dummy, dummy, groups_for_sites), 1):
        tr_sites = [site_names[i] for i in tr_idx]
        va_sites = [site_names[i] for i in va_idx]
        log(f"\n=== Fold {fold} | train sites {tr_sites} | val sites {va_sites} ===")
        tr_pools = {s: pools[s] for s in tr_sites}
        va_pools = {s: pools[s] for s in va_sites}
        rng_f = np.random.default_rng(SEED + fold * 17)
        Xdb_tr, y_tr, f_tr, _ = make_mixtures(tr_pools, N_TR, rng_f)
        Xdb_va, y_va, f_va, _ = make_mixtures(va_pools, N_VA, rng_f)

        feat_tr, feat_names = extract_features(Xdb_tr)
        feat_va, _ = extract_features(Xdb_va)

        # --- baselines / physics ---
        const_pred = np.full_like(y_va, 0.1)
        const_m = metrics_reg(y_va, const_pred)
        const_auc = metrics_auc(f_va, np.full_like(y_va, 0.5))

        phys_scores = {}
        best_phys_name, best_phys_s = None, -1
        for name in [c for c in feat_names if c.startswith("phys_")]:
            j = feat_names.index(name)
            pred = feat_tr[:, j] if False else feat_va[:, j]
            m = metrics_reg(y_va, pred)
            auc = metrics_auc(f_va, pred)
            phys_scores[name] = {**m, "auc": auc}
            if m["one_minus_rmse"] > best_phys_s:
                best_phys_s = m["one_minus_rmse"]
                best_phys_name = name
        # pick best physics on this fold's TRAIN (slightly cleaner), apply to val
        best_by_train = None
        best_tr = -1
        for name in [c for c in feat_names if c.startswith("phys_")]:
            j = feat_names.index(name)
            mtr = metrics_reg(y_tr, feat_tr[:, j])
            if mtr["one_minus_rmse"] > best_tr:
                best_tr = mtr["one_minus_rmse"]
                best_by_train = name
        j_phys = feat_names.index(best_by_train)
        phys_pred = np.clip(feat_va[:, j_phys], 0, 1)
        phys_m = metrics_reg(y_va, phys_pred)
        phys_auc = metrics_auc(f_va, phys_pred)

        # --- LightGBM regression + binary ---
        reg = train_lgbm_reg(feat_tr, y_tr, feat_va, y_va, SEED + fold)
        pred_reg = np.clip(reg.predict(feat_va, num_iteration=reg.best_iteration), 0, 1)
        reg_m = metrics_reg(y_va, pred_reg)
        reg_auc = metrics_auc(f_va, pred_reg)

        clf = train_lgbm_clf(feat_tr, f_tr, feat_va, f_va, SEED + fold + 99)
        pred_score = np.clip(clf.predict(feat_va, num_iteration=clf.best_iteration), 0, 1)
        clf_auc = metrics_auc(f_va, pred_score)

        # ridge on features (scaled)
        scaler = StandardScaler()
        Ztr = scaler.fit_transform(feat_tr)
        Zva = scaler.transform(feat_va)
        ridge = Ridge(alpha=10.0, random_state=SEED)
        ridge.fit(Ztr, y_tr)
        pred_ridge = np.clip(ridge.predict(Zva), 0, 1)
        ridge_m = metrics_reg(y_va, pred_ridge)

        # simple blend
        blend = np.clip(0.65 * pred_reg + 0.25 * phys_pred + 0.10 * pred_ridge, 0, 1)
        blend_m = metrics_reg(y_va, blend)
        blend_auc = metrics_auc(f_va, blend)

        log(
            f"  constant 0.1: 1-RMSE={const_m['one_minus_rmse']:.4f}  AUC(0.5)={const_auc}"
        )
        log(
            f"  physics[{best_by_train}]: 1-RMSE={phys_m['one_minus_rmse']:.4f}  AUC={phys_auc:.4f}"
        )
        log(
            f"  LightGBM: 1-RMSE={reg_m['one_minus_rmse']:.4f}  AUC(share)={reg_auc:.4f}  "
            f"AUC(clf)={clf_auc:.4f}  trees={reg.best_iteration}"
        )
        log(f"  Ridge: 1-RMSE={ridge_m['one_minus_rmse']:.4f}")
        log(f"  Blend 0.65/0.25/0.10: 1-RMSE={blend_m['one_minus_rmse']:.4f}  AUC={blend_auc:.4f}")

        fold_rows.append(dict(
            fold=fold,
            val_sites=va_sites,
            n_tr=len(y_tr),
            n_va=len(y_va),
            val_share_mean=float(y_va.mean()),
            val_pos_frac=float(f_va.mean()),
            const_1mrmse=const_m["one_minus_rmse"],
            const_auc=const_auc,
            phys_name=best_by_train,
            phys_1mrmse=phys_m["one_minus_rmse"],
            phys_auc=phys_auc,
            lgbm_1mrmse=reg_m["one_minus_rmse"],
            lgbm_auc_share=reg_auc,
            lgbm_auc_clf=clf_auc,
            lgbm_trees=int(reg.best_iteration or 0),
            ridge_1mrmse=ridge_m["one_minus_rmse"],
            blend_1mrmse=blend_m["one_minus_rmse"],
            blend_auc=blend_auc,
            phys_all={k: v for k, v in phys_scores.items()},
        ))
        oof_store.append((y_va, f_va, const_pred, phys_pred, pred_reg, pred_score, pred_ridge, blend))

    # aggregate
    def mean_key(key):
        return float(np.mean([r[key] for r in fold_rows]))

    summary = {
        "constant_1mrmse_mean": mean_key("const_1mrmse"),
        "physics_1mrmse_mean": mean_key("phys_1mrmse"),
        "physics_auc_mean": mean_key("phys_auc"),
        "lgbm_1mrmse_mean": mean_key("lgbm_1mrmse"),
        "lgbm_auc_share_mean": mean_key("lgbm_auc_share"),
        "lgbm_auc_clf_mean": mean_key("lgbm_auc_clf"),
        "ridge_1mrmse_mean": mean_key("ridge_1mrmse"),
        "blend_1mrmse_mean": mean_key("blend_1mrmse"),
        "blend_auc_mean": mean_key("blend_auc"),
    }
    log("\n=== CV means ===")
    for k, v in summary.items():
        log(f"  {k}: {v:.4f}")

    # Choose final recipe from CV
    candidates = {
        "physics": summary["physics_1mrmse_mean"],
        "lgbm": summary["lgbm_1mrmse_mean"],
        "ridge": summary["ridge_1mrmse_mean"],
        "blend": summary["blend_1mrmse_mean"],
    }
    winner = max(candidates, key=candidates.get)
    log(f"Selected v1 recipe by mean 1-RMSE: {winner} ({candidates[winner]:.4f})")

    # Train on all sites, more samples
    log("\nTraining final models on all sites...")
    rng_f = np.random.default_rng(SEED + 123)
    Xdb_all, y_all, f_all, _ = make_mixtures(pools, 20000, rng_f)
    # hold a small in-pool check only for early stopping (NOT reported as official CV)
    Xdb_es, y_es, f_es, _ = make_mixtures(pools, 3000, rng_f)
    feat_all, feat_names = extract_features(Xdb_all)
    feat_es, _ = extract_features(Xdb_es)
    reg_final = train_lgbm_reg(feat_all, y_all, feat_es, y_es, SEED)
    clf_final = train_lgbm_clf(feat_all, f_all, feat_es, f_es, SEED + 7)
    scaler = StandardScaler()
    Zall = scaler.fit_transform(feat_all)
    ridge_final = Ridge(alpha=10.0, random_state=SEED).fit(Zall, y_all)
    # physics name: most often selected in CV
    phys_votes = {}
    for r in fold_rows:
        phys_votes[r["phys_name"]] = phys_votes.get(r["phys_name"], 0) + 1
    phys_final_name = max(phys_votes, key=phys_votes.get)
    log(f"Final physics feature: {phys_final_name} (votes {phys_votes})")
    log(f"Final LGBM trees: {reg_final.best_iteration}")

    importances = sorted(
        zip(feat_names, reg_final.feature_importance(importance_type="gain")),
        key=lambda z: -z[1],
    )
    log("Top 15 LGBM gain features:")
    for name, gain in importances[:15]:
        log(f"  {name:24s} {gain:.1f}")

    # Predict test
    log("\nScoring Test.csv...")
    test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str})
    sample = pd.read_csv(DATA / "sample_submission.csv", dtype={"ID": str})
    cube, _ = parse_test_cube(test)
    feat_te, _ = extract_features(cube)
    pred_lgbm = np.clip(reg_final.predict(feat_te, num_iteration=reg_final.best_iteration), 0, 1)
    pred_phys = np.clip(feat_te[:, feat_names.index(phys_final_name)], 0, 1)
    pred_ridge = np.clip(ridge_final.predict(scaler.transform(feat_te)), 0, 1)
    pred_blend = np.clip(0.65 * pred_lgbm + 0.25 * pred_phys + 0.10 * pred_ridge, 0, 1)
    score = np.clip(clf_final.predict(feat_te, num_iteration=clf_final.best_iteration), 0, 1)

    if winner == "lgbm":
        share_hat = pred_lgbm
    elif winner == "physics":
        share_hat = pred_phys
    elif winner == "ridge":
        share_hat = pred_ridge
    else:
        share_hat = pred_blend

    # tiny numerical guard
    share_hat = np.clip(share_hat, 0.0, 1.0)
    score = np.clip(score, 0.0, 1.0)

    sub = sample.copy()
    sub["share_added_vessel"] = share_hat
    sub["score_added_vessel"] = score
    out_path = SUBS / "sub_v1.csv"
    sub.to_csv(out_path, index=False)
    checks = verify_submission(out_path, sample)
    log(f"Wrote {out_path}  checks_passed={checks['all_passed']}")
    log(json.dumps(checks["distribution"], indent=2))

    payload = {
        "seed": SEED,
        "n_windows_per_site": dict(zip(sites, [int(x) for x in counts])),
        "cv_folds": [
            {k: v for k, v in r.items() if k != "phys_all"} | {"phys_all": r["phys_all"]}
            for r in fold_rows
        ],
        "cv_means": summary,
        "winner": winner,
        "phys_final_name": phys_final_name,
        "phys_votes": phys_votes,
        "lgbm_trees_final": int(reg_final.best_iteration or 0),
        "feature_names": feat_names,
        "top_features": [{"name": n, "gain": float(g)} for n, g in importances[:25]],
        "submission_checks": checks,
        "elapsed_sec": time.time() - t0,
    }
    (REPORTS / "v1_metrics.json").write_text(json.dumps(payload, indent=2, default=str))
    log(f"Done in {time.time()-t0:.1f}s")
    return 0 if checks["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
