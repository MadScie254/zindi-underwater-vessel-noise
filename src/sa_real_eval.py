#!/usr/bin/env python3
"""Real-recording response analysis for the research write-up.

Question: how does the frozen-recipe v4-style estimator (LightGBM + XGBoost +
CatBoost on unmix features, validation floor t=0.10) respond on *real,
unlabelled* South African 15-minute windows from sites it never saw in training,
compared with (a) a received-energy baseline and (b) temporal / spectral controls?

Protocol
  * Training mixes: released SA backgrounds + 13 declared VTUAD v1.3.2 clips +
    physics families (train_v3_v4.make_dataset). Test.csv is never read.
  * Five site folds (same pairing as the paper's validation). Models for fold k
    are trained on mixes whose background site is NOT in fold k, and are applied
    to (i) held-out synthetic mixes and (ii) real windows from the held-out sites.
  * Real windows are sampled at random (seeded), non-overlapping, 15 min,
    contiguous, QC-passing. They carry no vessel labels: "flagged" means
    predicted share >= 0.10 after the floor, not "vessel present".
  * Uncertainty: cluster bootstrap over recorder-days (repeated observations).
No AIS is used anywhere, so there is no AIS ablation.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import unmix                                      # noqa: E402
import train_v3_v4 as tv                          # noqa: E402

OUT = ROOT / "reports" / "real_eval"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
FOLDS = [["10_Sea_Point", "13_Saldhana_Bay"], ["01_Richards_Bay", "03_Cape_Recife"],
         ["02_Durban", "06_Riy_Banks"], ["04_Bird_Island", "09_Fish_Hoek"],
         ["05_St_Croix_Island", "07_St_Francis"]]
FLOOR = 0.10
N_MIX = 12000
N_REAL = {"default": 600, "burst": 250}   # windows per site


def sample_real_windows(rng):
    """Random non-overlapping contiguous windows with metadata."""
    rows, wins = [], []
    for f in sorted((tv.DATA / "acoustics").glob("*.parquet")):
        site = f.stem
        burst = ("Cape_Recife" in site) or ("Riy_Banks" in site)
        L = 12 if burst else 15
        df = pd.read_parquet(f, columns=["recorder", "t", "dur"] + tv.COMMON).sort_values(["recorder", "t"])
        X = np.array(df[tv.COMMON].to_numpy(np.float64), copy=True)
        X[X <= -150] = np.nan
        dur = df["dur"].to_numpy(); t = pd.to_datetime(df["t"]).to_numpy(); rec = df["recorder"].to_numpy()
        valid = (dur >= 55) & np.isfinite(X).all(1) & (np.nanmin(X, 1) >= 0)
        n = len(df)
        dt = np.diff(t).astype("timedelta64[s]").astype(np.int64)
        gap_bad = np.concatenate([((dt < 50) | (dt > 70)) | (rec[1:] != rec[:-1]), [True]])
        cs_bad = np.concatenate([[0], np.cumsum(~valid)])
        cs_gap = np.concatenate([[0], np.cumsum(gap_bad)])
        starts = np.arange(0, n - L + 1)
        ok = ((cs_bad[starts + L] - cs_bad[starts]) == 0) & ((cs_gap[starts + L - 1] - cs_gap[starts]) == 0)
        cand = starts[ok]
        # non-overlapping thinning: greedy over a random order is costly; use a fixed grid
        cand = cand[(cand % L) == 0]
        k = N_REAL["burst" if burst else "default"]
        pick = np.sort(rng.choice(cand, size=min(k, len(cand)), replace=False))
        for i in pick:
            chunk = X[i:i + L].copy()
            if burst:
                canvas = np.full((15, 25), np.nan); canvas[0:12] = chunk; chunk = canvas
            wins.append(chunk)
            rows.append(dict(site=site, recorder=str(rec[i]), start=str(pd.Timestamp(t[i])), row_index=int(i),
                             day=f"{rec[i]}|{pd.Timestamp(t[i]).date()}"))
        print(f"  real {site}: {len(cand)} candidate windows, sampled {len(pick)}", flush=True)
    return np.stack(wins), pd.DataFrame(rows)


def baseline_excess_share(db):
    """Received-energy baseline for the share target: energy above the window's
    median minute (mid-high bands 100 Hz-7.9 kHz) as a fraction of window energy."""
    E = 10.0 ** (db[:, :, 5:] / 10.0)
    tot = np.nansum(E, axis=2)                                 # (n, 15)
    out = np.zeros(len(db))
    for i in range(len(db)):
        m = np.isfinite(tot[i]) & (tot[i] > 0)
        if m.sum() < 3:
            continue
        med = np.median(tot[i][m]); out[i] = np.clip((tot[i][m] - med).clip(min=0).sum() / tot[i][m].sum(), 0, 1)
    return out


def contrast_db(db):
    E = np.nansum(10.0 ** (db[:, :, 5:] / 10.0), axis=2)
    out = np.zeros(len(db))
    for i in range(len(db)):
        m = np.isfinite(E[i]) & (E[i] > 0)
        out[i] = 10 * np.log10(E[i][m].max() / np.median(E[i][m])) if m.sum() >= 3 else 0.0
    return out


def shuffle_minutes(db, rng):
    out = db.copy()
    for i in range(len(db)):
        out[i] = db[i][rng.permutation(15)]
    return out


def shuffle_bands(db, rng):
    out = db.copy()
    for i in range(len(db)):
        out[i] = db[i][:, rng.permutation(25)]
    return out


def feats(db):
    X, _ = unmix.extract_many(db)
    return tv.winsorize(X)


def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))


def floor(p): return np.where(p >= FLOOR, p, 0.0)


def cluster_boot(flag, day, rng, B=1000):
    days = np.unique(day); idx = {d: np.where(day == d)[0] for d in days}
    stats = []
    for _ in range(B):
        pick = rng.choice(days, size=len(days), replace=True)
        stats.append(np.mean(np.concatenate([flag[idx[d]] for d in pick])))
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def main():
    rng = np.random.default_rng(SEED)
    print("Training pool (same loader as v3/v4)...", flush=True)
    sa, sites = tv.load_sa_windows()
    clips = tv.load_vtuad_clips()
    db_mix, y_mix, f_mix, g_mix = tv.make_dataset(sa, sites, clips, N_MIX, rng, p_zero=0.62)
    X_mix = feats(db_mix)
    print("Sampling real windows...", flush=True)
    db_real, meta = sample_real_windows(np.random.default_rng(SEED + 1))
    X_real = feats(db_real)
    rr = np.random.default_rng(SEED + 2)
    variants = {"minute_shuffle": shuffle_minutes(db_real, rr), "band_shuffle": shuffle_bands(db_real, rr)}
    Xr_var = {k: feats(v) for k, v in variants.items()}
    rm = np.random.default_rng(SEED + 3)
    mix_var = {"minute_shuffle": shuffle_minutes(db_mix, rm), "band_shuffle": shuffle_bands(db_mix, rm)}
    Xm_var = {k: feats(v) for k, v in mix_var.items()}

    oof = np.zeros(N_MIX); oof_var = {k: np.zeros(N_MIX) for k in mix_var}
    real_p = np.zeros(len(meta)); real_var = {k: np.zeros(len(meta)) for k in variants}
    imp = []
    for k, fs in enumerate(FOLDS):
        tr = ~np.isin(g_mix, fs); va = np.isin(g_mix, fs)
        rv = meta["site"].isin(fs).to_numpy()
        models, _, _ = tv.fit_gbms(X_mix[tr], y_mix[tr], X_mix[va])
        pred = lambda X: np.clip(np.mean([np.clip(m.predict(X), 0, 1) for m in models.values()], axis=0), 0, 1)
        oof[va] = pred(X_mix[va])
        for n in mix_var: oof_var[n][va] = pred(Xm_var[n][va])
        real_p[rv] = pred(X_real[rv])
        for n in variants: real_var[n][rv] = pred(Xr_var[n][rv])
        g = models["lgbm"].booster_.feature_importance("gain"); imp.append(g / g.sum())
        print(f"fold {k+1}/5 done ({tr.sum()} train mixes, {va.sum()} val, {rv.sum()} real windows)", flush=True)

    res = {"n_mix": N_MIX, "n_real_windows": int(len(meta)), "floor": FLOOR}
    base_mix = baseline_excess_share(db_mix)
    res["synthetic_oof_1-RMSE"] = {
        "const0.1": 1 - rmse(y_mix, 0.1), "received_energy_excess_baseline": 1 - rmse(y_mix, base_mix),
        "ensemble_floor": 1 - rmse(y_mix, floor(oof)),
        "ensemble_floor_minute_shuffle": 1 - rmse(y_mix, floor(oof_var["minute_shuffle"])),
        "ensemble_floor_band_shuffle": 1 - rmse(y_mix, floor(oof_var["band_shuffle"])),
    }
    res["label_rmse_vs_0.1"] = rmse(y_mix, 0.1)
    # presence detection AUC on synthetic (diagnostic)
    from sklearn.metrics import roc_auc_score
    res["synthetic_oof_AUC_addition"] = {"ensemble": float(roc_auc_score(f_mix, oof)),
                                          "baseline": float(roc_auc_score(f_mix, base_mix)),
                                          "minute_shuffle": float(roc_auc_score(f_mix, oof_var["minute_shuffle"])),
                                          "band_shuffle": float(roc_auc_score(f_mix, oof_var["band_shuffle"]))}

    base_real = baseline_excess_share(db_real); con_real = contrast_db(db_real)
    meta["pred_share_raw"] = real_p; meta["pred_share_floor"] = floor(real_p)
    meta["baseline_excess_share"] = base_real; meta["contrast_db"] = con_real
    for n in variants: meta[f"pred_floor_{n}"] = floor(real_var[n])
    meta["flag"] = (meta["pred_share_floor"] > 0).astype(int)
    meta["flag_baseline"] = (meta["baseline_excess_share"] >= FLOOR).astype(int)
    meta["flag_minute_shuffle"] = (meta["pred_floor_minute_shuffle"] > 0).astype(int)
    meta["flag_band_shuffle"] = (meta["pred_floor_band_shuffle"] > 0).astype(int)
    meta.to_csv(OUT / "real_window_predictions.csv", index=False)
    np.save(OUT / "real_windows_db.npy", db_real.astype(np.float32))

    rows = []
    for s, d in meta.groupby("site"):
        r = dict(site=s, n=int(len(d)), n_days=int(d["day"].nunique()),
                 flagged=float(d["flag"].mean()), flagged_ci=cluster_boot(d["flag"].to_numpy(), d["day"].to_numpy(), rng),
                 mean_share=float(d["pred_share_raw"].mean()), p95_share=float(d["pred_share_raw"].quantile(0.95)),
                 baseline_flagged=float(d["flag_baseline"].mean()),
                 baseline_flagged_ci=cluster_boot(d["flag_baseline"].to_numpy(), d["day"].to_numpy(), rng),
                 minute_shuffle_flagged=float(d["flag_minute_shuffle"].mean()),
                 band_shuffle_flagged=float(d["flag_band_shuffle"].mean()),
                 spearman_model_vs_baseline=float(spearmanr(d["pred_share_raw"], d["baseline_excess_share"])[0]))
        rows.append(r)
    res["per_site"] = rows
    res["pooled"] = dict(
        flagged=float(meta["flag"].mean()), flagged_ci=cluster_boot(meta["flag"].to_numpy(), meta["day"].to_numpy(), rng),
        baseline_flagged=float(meta["flag_baseline"].mean()),
        minute_shuffle_flagged=float(meta["flag_minute_shuffle"].mean()), band_shuffle_flagged=float(meta["flag_band_shuffle"].mean()),
        spearman_model_vs_baseline=float(spearmanr(meta["pred_share_raw"], meta["baseline_excess_share"])[0]),
        spearman_model_vs_contrast_db=float(spearmanr(meta["pred_share_raw"], meta["contrast_db"])[0]))
    mi = np.mean(imp, axis=0)
    order = np.argsort(-mi)
    res["feature_gain_share_lgbm_mean_over_folds"] = [[unmix.FEATURE_NAMES[j], float(mi[j])] for j in order[:15]]
    (OUT / "real_eval_summary.json").write_text(json.dumps(res, indent=1))
    pd.DataFrame(rows).to_csv(OUT / "per_site_summary.csv", index=False)
    print(json.dumps({k: v for k, v in res.items() if k != "per_site"}, indent=1))


if __name__ == "__main__":
    main()
