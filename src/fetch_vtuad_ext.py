#!/usr/bin/env python3
"""Fetch a seeded random subset of additional classes from the SAME declared
dataset (VTUAD v1.3.2, DOI 10.5281/zenodo.23037895, CC BY 4.0) via HTTP range
reads of the per-class zips, and convert each clip to minute x 25-band linear
mean-square energy with the starter-notebook conversion (convert_vtuad.py).
WAVs are not kept on disk. No SA or Test data involved."""
import io, sys, time
import numpy as np, pandas as pd
from scipy.io import wavfile
from remotezip import RemoteZip
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from convert_vtuad import minute_band_power, ROOT

BASE = "https://zenodo.org/records/23037895/files/vtuad_wav_{}.zip?download=1"
PLAN = dict(cargo=12, passengership=12, tug=12, fishing=8, pleasurecraft=8, other=6, dredger=4, rescue=4)
rng = np.random.default_rng(2027)
recs, bands = [], []
meta = pd.read_csv(ROOT / "metadata.csv")
for cls, n in PLAN.items():
    t0 = time.time()
    try:
        with RemoteZip(BASE.format(cls)) as z:
            names = sorted(m for m in z.namelist() if m.endswith(".wav"))
            pick = rng.choice(len(names), size=min(n, len(names)), replace=False)
            for p in sorted(pick):
                nm = names[p]
                fs, x = wavfile.read(io.BytesIO(z.read(nm)))
                x = x.astype(np.float64) / (32768.0 if x.dtype == np.int16 else 2147483648.0 if x.dtype == np.int32 else 1.0)
                E = minute_band_power(x, fs)
                stem = nm.split("/")[-1]
                row = meta[(meta.label == cls) & meta.path.str.endswith("/" + stem)]
                uid = row.clip_uid.iloc[0] if len(row) else f"{cls}_{stem}"
                print(f"{cls}/{nm} fs={fs} min={len(E)} uid={uid}", flush=True)
                if len(E) >= 1 and np.isfinite(E).all() and (E > 0).all():
                    recs.append(dict(clip_uid=uid, label=cls, member=nm, n_min=len(E))); bands.append(E)
    except Exception as e:
        print(f"FAILED {cls}: {e!r}", flush=True)
    print(f"== {cls} done {time.time()-t0:.0f}s total clips={len(recs)}", flush=True)
    maxm = max(a.shape[0] for a in bands)
    arr = np.full((len(bands), maxm, 25), np.nan)
    for i, a in enumerate(bands): arr[i, :len(a)] = a
    np.savez_compressed(ROOT / "tol_bands_ext.npz", energy=arr, n_min=np.array([r["n_min"] for r in recs]),
                        labels=np.array([r["label"] for r in recs]), uids=np.array([r["clip_uid"] for r in recs]))
    pd.DataFrame(recs).to_csv(ROOT / "tol_bands_ext_index.csv", index=False)
print("DONE")
