# Checking the implementation

## Architecture

The crop predictor has four runtime dependencies. For the optional architecture comparison only, also put the Vesuvius Python package from [villa revision 728f25b](https://github.com/ScrollPrize/villa/tree/728f25be9a086c530cfaed82836b3da0036dc1db/vesuvius) on the Python import path with its model-building dependencies. Run `parity.py` from this directory with the same weights as the scanner.

```sh
python parity.py --weights weights --device cpu --cube test_cube.npy
python parity.py --weights weights --device mps --cube test_cube.npy
```

The script constructs the full official network, omitting its loss specification because no loss is computed. It loads every weight strictly. It compares the full output before sigmoid to the compact graph at zero relative and absolute tolerance. The first two batches contain fixed-seed synthetic inputs. With `--cube`, the third uses three views at −3, 0 and +3 voxels of a real scan. Without it the third batch is synthetic.

| Input (B, C, D, H, W) | Values checked per device | CPU max abs. error | Apple MPS max abs. error |
|---|---:|---:|---:|
| 1, 1, 17, 64, 64 | 4,096 | 0 | 0 |
| 2, 1, 17, 96, 128 | 24,576 | 0 | 0 |
| 3, 1, 17, 192, 192 | 110,592 | 0 | 0 |

Tested with the real third batch on Apple Silicon. These checks cover 139,264 output values per device. They compare two implementations **on the same device**. There is no claim of bitwise equality between different devices. No CUDA hardware was used.

To reproduce the third batch with the source in [SOURCES.md](SOURCES.md), use a locally complete Zarr array for PHerc0841 and the following coordinates in ZYX order. The script will also work with another native uint8 cube.

```python
import numpy as np
import zarr

a = zarr.open_array("volume.zarr/0", mode="r")
np.save("test_cube.npy", a[13056:13312, 4096:4352, 3968:4224])
```

## Geometry and tiling

`python -m unittest discover -v` covers sixteen checks. A synthetic linear ramp verifies rotation, bending and interpolation through a backward projection. A reversal test checks the symmetry of paired depth responses. An identity predictor with unequal weights exercises overlap, clipping, a one-plane slab, non-multiple dimensions and multiple group sizes. Other tests check narrow and broad peaks, clamped endpoints, tied thresholds, masking, trilinear sampling in XYZ order and out-of-box geometry. Further tests cover constants, missing coverage, invalid checkpoints, compact z-offsets, refusal to overwrite, and incomplete-output flags. No network access or checkpoint is needed for the unit tests.

A separate end-to-end check on an empty 99 × 83 × 103 array, once in full and once for [92, 98), loaded the real weights and wrote the expected two all-zero arrays at the correct coordinates. That exercise only covers the blank-input path.

## Native data check

Two native data checks compared the compact CLI to independently tiled larger boxes. The plain box used the upstream network implementation. Both contrast runs used the compact graph. Input was the PHerc0500P2 scan in [SOURCES.md](SOURCES.md), cropped to ZYX `5472:5856, 1728:2048, 1344:1856`. All three start indices align to the stride. The raw C-order uint8 clip has SHA-256 `14bd342bd9e36e150b5d5b49e0ef05ece698415948dd4262f5277633c549db2a`.

On Apple MPS, `--z 191 193` produced two 320 × 512 slices. We compared only `[:, 158:226, 158:418]`, where every contributing cube has the same input in both runs. For the plain variant, all 35,360 uint8 values matched, with 44 distinct output values and a maximum absolute difference of zero. The matched block's C-order SHA-256 is `40ece33ff4ef2e7605ec47059d4b0365a652fe6b1673a3cfbbaddd8ea161f0fd`. With contrast enabled, all 35,360 values also matched, with 38 distinct values and a maximum absolute difference of zero. The contrast block's C-order SHA-256 is `672b486b962da1a0f0f1478fbffc687547eb9db15c43d7952849911ddab739b6`. This tests the scanner path on a nonempty input independently of the annotation check. It does not test accuracy.

## Native ink measurement

The [three regions](SOURCES.md#how-evaluation-locations-were-chosen) give 526,496 eligible cells, including 136,910 reference positives. The plain method projects the depth scores with no subtraction. AP uses distinct thresholds with tied scores grouped, weighted by each increment in recall. The 'higher' column counts the fraction of ink-positive cells where the score at the surface exceeds the mean of its two off-surface scores. Margin averages that signed difference over all positive cells.

| Region | Eligible | Ink | Variant | Surface AP | −12 AP | +12 AP | Higher | Margin |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| PHerc0500P2 | 294,912 | 84,308 | Plain | .70185 | .49817 | .44177 | 67.82% | .03248 |
| PHerc0500P2 | 294,912 | 84,308 | Contrast | .68428 | .39404 | .38864 | 68.85% | .03622 |
| PHerc0841 | 174,080 | 34,952 | Plain | .45478 | .21346 | .20436 | 69.29% | .03806 |
| PHerc0841 | 174,080 | 34,952 | Contrast | .47793 | .15988 | .22057 | 73.33% | .04637 |
| PHerc0009B | 57,504 | 17,650 | Plain | .43352 | .35124 | .67457 | 92.24% | .08493 |
| PHerc0009B | 57,504 | 17,650 | Contrast | .43139 | .27717 | .47565 | 91.54% | .09285 |
| Equal panel weight | | | Plain | .53005 | .35429 | .44023 | 76.45% | .05182 |
| Equal panel weight | | | Contrast | .53120 | .27703 | .36162 | 77.91% | .05848 |

We used 12 smaller exploratory regions to choose the attenuation of one quarter per side. Before running the larger contrast boxes we chose to retain the variant only if equal-weight mean surface AP and localization improved. We had already inspected the plain prediction on PHerc0500P2 at that point. This exploratory comparison has three panels, with many correlated cells per panel. The change in the mean does not establish a general improvement. Only PHerc0841 gains surface AP.

The third region shows a failure worth inspecting. For the plain method its average positive score falls from .45447 to .38542 at +12, yet the ranking of positives among negatives improves substantially. Thus the within-cell fraction alone cannot establish accurate localization. All off-surface comparisons use the original center labels. A positive may lack ink on an adjacent sheet or have other unrelated writing nearby.

### Registration sensitivity

As a diagnostic after the main run, we compared raw scan texture against the published flattened CT at five 128 × 128 windows per panel. The four corners and a central window overlap on the smaller panel. We removed slow spatial variation with a four-cell Gaussian, evaluated normalized cross-correlation on integer translations up to 14 samples in each direction, and checked the reversed depth order. This step uses neither ink annotations nor predictions. The correlations peak at (depth, row, column) = (0, 0, 0) for all ten windows in the first two panels and (0, −5, −5) for all five windows on PHerc0009B.

On a common 52,804-cell interior of PHerc0009B, querying scores at row and column offsets of −5 changes AP from .44139 to .47029 at the surface and from .68439 to .71378 at +12. The gap persists. The opposite shift gives .41373 and .64443. For contrast on the same interior, the −5 shift changes surface AP from .44023 to .46912 and +12 AP from .48546 to .50483. Even with contrast the strongest of these three rankings is displaced. The table above retains the published geometry throughout. No offsets enter inference or the main comparison. Further investigation of local geometry and neighboring sheets is warranted before interpreting writing.

## Reproduce the measurements

Run the following from the repository root. The first two commands need only NumPy. To regenerate the chart also install Matplotlib.

```sh
python audit.py
python sensitivity.py
python panels.py
```

Each `PHerc*.npz` archive contains only numeric or Boolean arrays. `label` is the majority-or-tie ink target and `known` is the eligibility mask. `rc` gives the start row and column in the flattened cell grid. `xyz` and `normal` hold native scanner positions and unit normals, in X, Y, Z order. `origin` and `stop` describe the half-open evaluation box in Z, Y, X order. The planes of `plain` and `contrast` give trilinearly sampled scores at 0, −12 and +12 voxels, in that order. Resampling both variants directly from all three larger boxes reproduced all six arrays exactly on the test machine.

To check against a fresh scan, supply a completed full score array or a whole-width z-band containing the box in [SOURCES.md](SOURCES.md). For example, a PHerc0009B score array produced with `--z 7776 8160` covers its entire box. This is a substantial computation. The smaller two-slice smoke test in the README does not cover it.

```sh
python resample.py scores.zarr PHerc0009B.npz
```

This prints the mean and maximum absolute deviations from the contrast scores, followed by the five metrics. To reproduce plain predictions in a separate copy, change the return expression `contrast((smooth(p, shift) + smooth(q, -shift)) * 0.5)` in `field.py` to `(smooth(p, shift) + smooth(q, -shift)) * 0.5` and compare to `record["plain"]` in `resample.py`.

For the three contrast boxes in table order, processing 240, 343 and 120 crops took approximately 1,707, 3,216 and 1,003 seconds respectively on a shared Apple Silicon machine with MPS. Whole cross-sections can be much larger. We have not timed a full scroll.

## Interpretation

The network outputs a scalar ink score, with no per-volume normalization. Local orientation and curvature are estimates and can be wrong, especially at crushed layers and folds. A full-crop output includes a support mask. Always combine the volumes using that mask, as the scanner does. The local encoder has no access to global registration, so it cannot resolve arbitrarily complex sheet geometry. A response near a surface can come from an adjacent sheet. The legibility of consecutive letters is for a human reader to assess.
