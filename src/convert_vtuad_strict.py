#!/usr/bin/env python3
"""Convert all VTUAD v1.3.2 strict-interval vessel clips (509; DOI 10.5281/zenodo.23037895,
CC BY 4.0) to minute x 25-band mean-square energy with the organisers' starter
minute_band_power(). No SA or Test data involved."""
import io, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from scipy.io import wavfile
sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_vtuad import minute_band_power

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "vtuad_strict"
reg = pd.read_csv(D / "registry_anonymized.csv")
reg["stem"] = reg["path"].str.replace("./", "", regex=False)
z = zipfile.ZipFile(D / "vtuad_strict_wav_vessel.zip")
recs, arrs = [], []
for nm in sorted(m for m in z.namelist() if m.endswith(".wav")):
    fs, x = wavfile.read(io.BytesIO(z.read(nm)))
    if x.ndim > 1: x = x[:, 0]
    x = x.astype(np.float64) / (32768.0 if x.dtype == np.int16 else 2147483648.0 if x.dtype == np.int32 else 1.0)
    try:
        E = minute_band_power(x, fs)
    except ValueError:
        continue
    stem = "vessel/" + nm.split("/")[-1]
    r = reg[reg.stem == stem]
    if not len(r) or not np.isfinite(E).all() or (E <= 0).any():
        print("skip", nm, len(r), np.isfinite(E).all()); continue
    r = r.iloc[0]
    recs.append(dict(clip_uid=r.clip_uid, label=r.label, hull_id=r.hull_id, stem=stem, n_min=len(E), fs=fs))
    arrs.append(E)
maxm = max(a.shape[0] for a in arrs)
arr = np.full((len(arrs), maxm, 25), np.nan)
for i, a in enumerate(arrs): arr[i, :len(a)] = a
np.savez_compressed(D / "strict_tol_bands.npz", energy=arr, n_min=np.array([r["n_min"] for r in recs]))
pd.DataFrame(recs).to_csv(D / "strict_tol_bands_index.csv", index=False)
print(len(recs), "clips; minutes:", sum(r["n_min"] for r in recs))
