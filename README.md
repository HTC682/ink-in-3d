# Ink in 3D

A 3D ink score for each voxel of a raw CT scan. The predictor gets **one 256 × 256 × 256 uint8 cube**. It estimates the local sheet direction, samples a family of curved sheets inside the cube and maps a frozen [Reader V4](https://huggingface.co/domenicor046/reader-v4) model's scores back onto the scanner grid. There is no mesh input. A reader of a completed score volume can later intersect it with any surface.

The same checkpoint and settings are used everywhere. The crop predictor receives no global coordinates, umbilicus, neighboring crops or annotations. The tiler only averages overlapping predictions. We have not trained or fine-tuned any model. The [3D Ink Detection Prize rules](https://scrollprize.org/prizes#3d-ink-detection-prize) expressly allow Reader V4.

## What the experiment shows

The submitted predictor compares a candidate sheet with the responses 12 voxels away on each side. In 526,496 labeled cells, giving each of three regions equal weight, the share of positive locations scoring above the mean of their two neighbors rose from 76.45% to 77.91%. Mean surface average precision (AP) moved only from .53005 to .53120. One region improved and two declined. These are small, spatially correlated samples, with no claim of readable text or a win.

![All annotated regions and raw score comparisons](panels.png)

Recompute the table with **NumPy alone** using `python audit.py`. The [measurements and failure analysis](CHECKS.md#native-ink-measurement) include both sides of every region. None of the sample files enter inference.

## Run

Use a Python 3.12 virtual environment. The pinned versions match local testing. On a GPU machine, install the appropriate PyTorch wheel for the platform. CUDA has not been tested here.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
mkdir weights
curl -fL -o weights/reader-v4.pth https://huggingface.co/domenicor046/reader-v4/resolve/56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth
python scan.py volume.zarr/0 score-band.zarr --weights weights --device cuda --z 190 192
```

The checkpoint SHA-256 is checked before loading. Use `--device mps` on Apple Silicon or `--device cpu` for a slower CPU path. The input must be a **single Zarr array** of native voxels in Z, Y, X order, with nominal isotropic spacing of 8–9 µm. The 256-voxel side must not exceed 2.5 mm. For instance 256 × 9.366 µm is 2.398 mm. For scans where level 0 is an array, pass its path as above, not the group.

The interval [190, 192) writes two whole cross-sections. The program reads surrounding voxels of the input for cubes that overlap the interval. To process the entire volume, omit `--z`. Always use a new destination. Whole scrolls are expensive. Check the cost of a representative band first.

The output is a compact Zarr v2 array. Read it in Z, Y, X order and divide the uint8 scores by 255. The origin in the input is `out.attrs["origin_zyx"]`. For a z-range, **output slice zero is the first slice requested**. Check that `out.attrs["complete"]` is true. The scores rank candidate ink and are not calibrated probabilities.

## One-crop interface

```python
from field import full_crop
from local import load_model

model = load_model("weights", "cpu")
scores, support = full_crop(cube, model, "cpu")
```

Both returned arrays match the input shape. Treat zero support as outside the valid prediction area. Only the central 124³ region can contribute. The CLI uses the compact equivalent, `infer_core`, saving memory at the margins.

## Method

1. Estimate a normal from the dominant eigenvector of a weighted structure tensor of the central 192³ voxels. The frame fixes the in-plane vertical using the array axes. No global position is supplied.
2. Estimate a quadratic height function with five coefficients by robust least squares on local gradient directions. Bound the bend to 15 voxels. Sample 37 depths from −108 to +108 at six-voxel intervals. Each input is a 17-plane stack of 192 × 192 samples taken along local normals. Interpolation at the edge clamps to the cube.
3. Apply the frozen reader twice per depth, with opposite depth orders and a corresponding in-plane reflection. Undo the reflection. Combine the two responses with Gaussian depth weights (σ = 4.5 voxels) centered at opposite half-step offsets. This limits sensitivity to a reversal of the normal.
4. Let `S[i]` be this response at depth index `i`. Compute `max(0, S[i] - 0.25 * (S[i-2] + S[i+2]))`, clamping neighbor indices at the endpoints. A broad response is attenuated and an isolated peak is preserved. This happens before any projection or blending, entirely within the cube.
5. Interpolate back onto the native grid using the inverse local frame and height field. Taper the contribution near the prediction boundary. The same 96-voxel lattice is used for whole volumes and z-ranges. At all voxels a nearest center is at most √3 × 48 voxels away, inside the supported region under any rotation. Empty central blocks are skipped.

`compact.py` implements the fixed inference graph in PyTorch, with no training framework required. It combines a 3D attention and max projection with a six-stage 2D residual encoder and skip decoder. [Verification](CHECKS.md) describes the comparisons and limitations.

## Provenance

The new inference and evaluation code, the tests and documentation were developed with OpenAI Codex. [Sources and attribution](SOURCES.md) lists the exact checkpoint, upstream implementation and scan sources. Reader V4 is by Domenico Russo. The [MIT license](LICENSE) covers the original code. The three sample archives, their measurements and comparison chart are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) with attribution in [SOURCES.md](SOURCES.md). The unmodified upstream model is linked above. No papyrological reading or discovery of letters is claimed.
