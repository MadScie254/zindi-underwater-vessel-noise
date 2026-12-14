#!/usr/bin/env python3
"""Convert declared VTUAD v1.3.2 class WAVs to 25-band minute linear energy."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import periodogram

ROOT = Path(__file__).resolve().parents[1] / "data" / "vtuad"
CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))


def minute_band_power(samples, sample_rate_hz):
    """Starter-notebook conversion: complete-minute mean-square, shape (minutes, 25)."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 1:
        samples = samples[:, 0] if samples.ndim == 2 else samples.ravel()
    fs = float(sample_rate_hz)
    segment_size = int(2 * fs)
    minutes = samples.size // (30 * segment_size)
    if minutes == 0:
        return np.full((0, 25), np.nan)
    segments = samples[: minutes * 30 * segment_size].reshape(-1, segment_size)
    frequency, psd = periodogram(
        segments, fs=fs, window="hann", detrend="constant",
        return_onesided=True, scaling="density", axis=1,
    )
    power = np.full((len(segments), 25), np.nan)
    df = frequency[1] - frequency[0]
    for band, centre in enumerate(CENTRES):
        low, high = centre / 10 ** 0.05, centre * 10 ** 0.05
        bins = (frequency >= low) & (frequency < high)
        if high <= fs / 2 and bins.any():
            power[:, band] = psd[:, bins].sum(axis=1) * df
    return power.reshape(minutes, 30, 25).mean(axis=1)


def main():
    meta = pd.read_csv(ROOT / "metadata.csv")
    records = []
    bands = []
    for cls in ["pilotvessel", "tanker", "sailing"]:
        d = ROOT / "wav" / cls
        for wav in sorted(d.glob("*.wav")):
            fs, x = wavfile.read(wav)
            if x.dtype == np.int16:
                x = x.astype(np.float64) / 32768.0
            elif x.dtype == np.int32:
                x = x.astype(np.float64) / 2147483648.0
            else:
                x = x.astype(np.float64)
                peak = np.max(np.abs(x)) or 1.0
                if peak > 1.5:
                    x = x / peak
            E = minute_band_power(x, fs)
            row = meta[meta.path.str.endswith("/" + wav.name) | meta.path.str.endswith(wav.name)]
            uid = row.clip_uid.iloc[0] if len(row) else wav.stem
            label = row.label.iloc[0] if len(row) else cls
            dur = float(row.duration_sec.iloc[0]) if len(row) else np.nan
            print(f"  {cls}/{wav.name}: fs={fs} n={x.shape} minutes={len(E)} label={label} dur={dur}")
            if len(E):
                records.append(dict(clip_uid=uid, label=label, file=str(wav), n_min=len(E),
                                    duration_sec=dur, sample_rate=int(fs)))
                bands.append(E)
    if not records:
        raise SystemExit("no clips converted")
    out = ROOT / "tol_bands.npz"
    # ragged: save object or padded
    maxm = max(a.shape[0] for a in bands)
    arr = np.full((len(bands), maxm, 25), np.nan)
    for i, a in enumerate(bands):
        arr[i, : a.shape[0]] = a
    meta_out = pd.DataFrame(records)
    meta_out.to_csv(ROOT / "tol_bands_index.csv", index=False)
    np.savez_compressed(out, energy=arr, n_min=np.array([r["n_min"] for r in records]),
                        labels=np.array([r["label"] for r in records]))
    print(f"Wrote {out} clips={len(records)} max_minutes={maxm}")


if __name__ == "__main__":
    main()
