# Sources and experimental separation

## Models and code

The only checkpoint needed is [Domenico Russo's Reader V4](https://huggingface.co/domenicor046/reader-v4/tree/56c942feb458384fc0c7848934f67f3c6d393aaf), [MIT](https://github.com/DomRusso2/reader-v4). The local filename is `reader-v4.pth`, its size is 138,383,307 bytes and its SHA-256 is `d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb`. The reader is used as released. The inference graph in `compact.py` implements the architecture of that checkpoint with PyTorch operations. Its reference is the [Vesuvius Challenge implementation](https://github.com/ScrollPrize/villa/tree/728f25be9a086c530cfaed82836b3da0036dc1db/vesuvius/src/vesuvius/ink_detection), under the [MIT license](VESUVIUS-LICENSE). The [public rules](https://scrollprize.org/prizes#3d-ink-detection-prize) specifically list Reader V4 as a permitted existing model.

**Training volumes for this work: none.** No optimization of model weights, self-supervision, pseudo-label generation for training, fine-tuning, teacher inference for distillation or other training was performed. There is no new training run. See the [author's model card](https://huggingface.co/domenicor046/reader-v4) for the upstream training. Earlier development comparisons also used the unmodified public [Reader V3](https://huggingface.co/domenicor046/reader-v3) and [ScrollPrize ink_9um](https://huggingface.co/scrollprize/ink_9um). Neither is a dependency of this method.

## CT and annotations

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum Papyri.* Vesuvius Challenge.

See the [citation and data license policy](https://scrollprize.org/data#how-to-cite), [open data bucket](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/), [ink annotations](https://scrollprize.org/data_datasets#ink-labels-2026-07) and the [public high-resolution data](https://huggingface.co/buckets/scrollprize/datasets/tree/ink). The data and any derived samples are subject to the original terms, including [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) where applicable. Preserve attribution and identify changes. Vesuvius Challenge and the model authors have not endorsed this project.

The following are native evaluation sources. Each array is in the public bucket at `<scroll>/volumes/<array>/0/`. Ranges are zero-based half-open Z, Y, X. The listed output boxes contain all scored locations and a margin. A 128-voxel halo around the boxes was made available for cube extraction. Only the contents of each single input cube are passed into the predictor.

| Scroll | Array | Contiguous output box |
|---|---|---|
| PHerc0500P2 | `20250820143440-9.362um-1.2m-113keV-masked.zarr` | 5472:5952, 1728:2016, 1248:2112 |
| PHerc0841 | `20250821151531-9.366um-1.2m-113keV-masked.zarr` | 14592:15168, 3744:4320, 3264:3840 |
| PHerc0009B | `20250521125136-8.640um-1.2m-116keV-masked.zarr` | 7776:8160, 4032:4320, 3840:4320 |

A separate parity fixture was taken from PHerc0841 at 12992:13376, 4032:4416, 3904:4288. Its C-order raw uint8 SHA-256 is `ac1db5fa506012b4c0d862494776d98bb333a0765588b733df252b116f818534`. The central 256³ subarray is used in the [architecture check](CHECKS.md).

## How evaluation locations were chosen

For measurement, surface coordinates determine a region of interest, independently of the model. Within each box inference runs on a fixed 96-voxel whole-scan lattice in all three dimensions and returns a volume, with no dependence on the surface or mask. Surface coordinates are used again **after** the predictions are complete to compare them with public labels. The process used these high-resolution paths, public registration transforms and unrolled 4 × 4 cell ranges.

| Surface | Transform under `<scroll>/transforms/` | Rows, columns |
|---|---|---|
| `ink/0500p2/-1` | `20250526151718-to-20250820143440-r2` | 4832:5216, 1120:1888 |
| `ink/841/w00` | `20260319124803-to-20250821151531-r2` | 2496:2816, 2976:3520 |
| `ink/0009b/auto_grown_20250919055754487_inp_hr_2um` | `20250521125136-to-20250820154339-r2` | 5696:5952, 3232:3488 |

Each position is a 4 × 4 cell of high-resolution pixels. Eligibility requires full coverage by both the public validation and supervision masks and usable geometry. A cell counts as positive with at least eight positive ink-label subpixels. The panels were selected on a 32-cell lattice by eligible area before reading their target values for this measurement. They exclude the original exploratory windows with gaps of 192, 192 and 128 cells, respectively. These are additional regions of familiar scrolls. The upstream reader may have seen some data before and the targets include pseudo-labels, so this is not a blind generalization test.

Registration interpolates the high-resolution surface at the center of each cell and applies the published affine and thin-plate spline map into scanner coordinates. The score is sampled trilinearly in the final uint8 volume. The evaluation also samples 12 scanner voxels to either side along the estimated local normal. Registration errors, annotation gaps and ink on neighboring sheets limit this check.

## Reuse of the published samples

The three `PHerc*.npz` archives, the reported measurements derived from them and `panels.png` are distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Credit the Vesuvius Challenge data creators listed above, and HTC682 for the extraction, resampling, evaluation and comparison. Changes include spatial aggregation, registration, masking, normal estimation and sampling two sets of model responses. The MIT license in this repository covers the original software. The upstream reference retains [its own notice](VESUVIUS-LICENSE). The checkpoint is downloaded separately from the pinned model revision.
