# PS2 DRAM dataset v2 — 700 pairs

Generated 2026-08-11 with `PS 2/code/generator_v2.py`. All four sets passed `qc_v2.py`.

## Contents

| File | Pairs | Size | Seed | Flags |
|---|---|---|---|---|
| `train.tgz` | 500 | 847 MB | 42 | standard mix |
| `val.tgz` | 100 | 209 MB | 999 | standard mix |
| `hard_noise.tgz` | 50 | 139 MB | 555 | `--noise-scale 2.0` |
| `hard_periodic.tgz` | 50 | 130 MB | 777 | `--pure-periodic` |

Each tarball unpacks to `<set>/images/` (2 PNGs per pair), `<set>/gt_check/` (12 sample overlays), `<set>/ground_truth.csv`.

**Shipped as tarballs, not loose files.** A PNG write to this synced folder costs ~436 ms versus ~16 ms on local disk — 27×. Writing 2 100 loose files would have taken over an hour; four large sequential writes took minutes. Unpack locally:

```bash
cd "PS 2/data/v2" && for f in *.tgz; do tar xzf "$f"; done
```

Each set's `ground_truth.csv` and 4 sample overlays are also present **unpacked** so you can inspect labels and spot-check placement without extracting 1.4 GB.

## Verified results (stock `localizer.localize(ref, search)`, no kwargs)

| Set | Solvable subset | pure_periodic subset |
|---|---|---|
| `train` | **100%** ≤5 px, mean 0.53 px (n=22) | 16.7% ≤5 px, mean 238 px (n=18) |
| `val` | **100%** ≤5 px, mean 0.49 px (n=24) | 0% ≤5 px, mean 342 px (n=7) |
| `hard_noise` | **100%** ≤5 px, mean 0.77 px (n=20) | 0% ≤5 px, mean 265 px (n=3) |
| `hard_periodic` | — | 0% ≤5 px, mean 330 px (n=8) |

Heavy noise (2.0×) costs almost nothing: 0.49 → 0.77 px. The noise ladder is not the hard axis. Periodicity is.

## ⚠️ Score `pure_periodic` separately

`train` contains 54 pure-periodic pairs (11%), `val` 7 (7%), `hard_noise` 3 (6%), `hard_periodic` all 50.

Pooling them gives a misleading number. Measured on `train`: pooled accuracy reads **83.3%**, but the split is **100% solvable / 16.7% pure-periodic**. The set is not 83% good — it is 100% good plus a bucket of pairs that no algorithm can solve, because with no scribe lines and no intra-die structure every die cell is genuinely identical after 10× decimation.

Filter with the `pure_periodic` column. `qc_v2.py` does this automatically.

## Reading the CSV

| Column | Note |
|---|---|
| `true_x`, `true_y` | **use these** — GT centre in final search-image px, *after* raster shear and barrel distortion |
| `ideal_x`, `ideal_y` | pre-optics value, audit only — differs from `true_x/y` by up to ~15 px |
| `ref_box_px` | reference footprint side in search px, **88.5–112.9**. Do **not** hard-code 100. |
| `pure_periodic` | 1 = unsolvable by design, score separately |
| `aperiodic_frac` | fraction of the reference window covered by scribe / MAT strip / dummy block |
| `zoom_ratio`, `rotation_deg`, `scale_jitter` | relative geometry; oracle scale = `zoom_ratio × scale_jitter / 10` |

## Reproducing

Each pair is seeded by `(seed, pair_id)`, so runs are **chunk-invariant and independently reproducible**:

```bash
cd "PS 2/code"
python generator_v2.py --num 500 --out ../data/v2/train --seed 42 --overlays 12
# identical output, resumable:
python generator_v2.py --num 250            --out ../data/v2/train --seed 42 --overlays 12
python generator_v2.py --num 250 --start 250 --out ../data/v2/train --seed 42 --overlays 12
```

Verified byte-identical. The CSV is flushed per pair, so an interrupted run leaves a valid CSV matching exactly the images on disk, and `--start` resumes.

## QC

```bash
cd "PS 2/code"
python qc_v2.py --data ../data/v2/train --sample 30
python qc_v2.py --data ../data/v2/hard_periodic --sample 14 --expect-fail
```

## Housekeeping

`data/v2/_spd/` is a leftover write-speed benchmark directory (20 junk PNGs). The sandbox could not delete it — permission denied on the mount. Delete it manually.
