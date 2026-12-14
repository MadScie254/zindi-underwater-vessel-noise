# Declared external data: VTUAD v1.3.2 subset

- Source: https://zenodo.org/records/23037895
- DOI: 10.5281/zenodo.23037895 (concept DOI 10.5281/zenodo.22274549)
- Licence: CC BY 4.0
- Version used: v1.3.2 (the version named in the challenge starter)
- Role: vessel-passage components in synthetic training and validation mixes only.
  Not used to identify or recover any hidden Test.csv background or passage.
- `Test.csv` was not used for training, threshold selection, or calibration.

## Files downloaded (SHA-256)

```
7fcc57ddf4fd2e41c99d8694088fdeea9add9606a6cf2519b50f43aa9dedb34a  metadata.csv
f2fa4b6cc3414dbb3170ba779d788fa061bad31fe4d102d74261665cd086c382  CITATION.cff
cace1bffdb03e2af30116f549489b55a15cf944a12409466359a0f23916d1fa5  dataset_card.md
250135390f05ac4d5533b29ef3c720283c9d6998b6a9a9f8eec19ba509393504  vtuad_wav_pilotvessel.zip
65e104105f65e94ccced6a7eab282a4a38fb14d6469c49f03b1c63c564316d3b  vtuad_wav_tanker.zip
af5a1e53b75f4a9318e69470434fa4d11ca07b45ca7c5da0803a0b48060273e6  vtuad_wav_sailing.zip
```

## Clips actually converted and mixed (13)

| clip_uid         | label        | file     | minutes | duration_s | fs (Hz) |
|------------------|--------------|----------|---------|------------|---------|
| 33540a09be3ae798 | pilotvessel  | 302.wav  | 7       | 420        | 32000   |
| 06396f8ad0235f19 | pilotvessel  | 97.wav   | 2       | 120        | 32000   |
| 8058b00a3abd8988 | tanker       | 301.wav  | 7       | 420        | 32000   |
| 7b0fb117dfbdc49b | tanker       | 346.wav  | 4       | 240        | 32000   |
| 685301acb4616199 | tanker       | 377.wav  | 8       | 480        | 32000   |
| af69368fb85d7b26 | tanker       | 503.wav  | 7       | 420        | 32000   |
| 39d0e23a6dad4304 | tanker       | 9.wav    | 7       | 420        | 32000   |
| 91111912ce21ca85 | sailing      | 114.wav  | 8       | 480        | 32000   |
| 0ac862dc51974960 | sailing      | 115.wav  | 4       | 240        | 32000   |
| 90f07cfff220241c | sailing      | 166.wav  | 4       | 240        | 32000   |
| 75e4953624aa929c | sailing      | 464.wav  | 6       | 360        | 32000   |
| 6da16b334b71b075 | sailing      | 465.wav  | 5       | 300        | 32000   |
| fa5c398acc9ab070 | sailing      | 510.wav  | 7       | 420        | 32000   |

Conversion follows the official starter `minute_band_power()` (2 s Hann periodograms, 30-segment minute mean in linear units, 25 decidecade bands 31.6–7943.3 Hz).
