# Reading the numerical results

Paths below are relative to `results/` unless stated otherwise. CSV is
UTF-8 with a header. Array indices and draw numbers start at 0. Empty
cells mean that a score is undefined or the measurement does not apply.
To reproduce the main comparison directly, run `python reproduce.py`
at the package root.

## One reader, three identifiers

- `episode` combines source, label count and draw: `B004_000` uses
  four Bentheimer sections from draw 0. `code/supports.csv` lists
  every selected depth, its order and the seed. The `target` column of
  that file names the rock providing those sections.
- `item` adds reader and augmentation: `B004_000/u/graft` is one fit
  of the primary U-Net with RimLift. Each of the 2,976 rows of
  `fits.csv` identifies exactly one such fit.
- `item` plus `scan` identifies an evaluation in `scores.csv`.
  A reader evaluated on more than one scan contributes more than one
  row, never a new fit. There are 3,696 evaluations. Restrict
  to `mode=same` for the within-scan comparisons.

`source` is P (Pak WI), B (Bentheimer) or W (Ketton WF1 base).
`scan` can also be A, N6, N12 or WM; see [data](code/DATA.md).
A block pairs the same draw number across P, B and W. Each rock has its
own supports, generators, intensity scale and readers.

### Working names in the code

| `arm` | Method in the article |
| --- | --- |
| `d4` | Measured CT and labels, including the shared flips and rotations |
| `fixed` | CT generation on observed labels |
| `layout` | Direct copy of a relocated oil profile and its immediate rim |
| `wide` | Wide copy |
| `redraw` | Generate the full CT image from all eight classes of the direct-copy mask |
| `graft` | RimLift |
| `graft_static`, `fiber` | No relocation, whole-section synthesis |
| `graft_oil`, `graft_all` | Free rim, fixed surroundings |
| `graft_free`, `graft_pixel` | Free grey levels, fixed pixels |
| `graft_orth`, `graft_drift` | Oil-only lift, no reverse correction |
| `graft_post`, `graft_mean` | Post hoc lift, regression |
| `_x1`, `_x4` | Target oil area of one or four times the host's (default: two) |
| `_b0`, `_w4`, `_w16`, `_crop` | Uniform donor sampling, two edit widths, local centring |

The dictionary `DISPLAY` in [art/evidence.py](art/evidence.py) maps
the other methods. `reader` is `u` (primary U-Net), `native` (same
architecture at native resolution), `long` (2,000 updates), `res`
(residual U-Net), `mobile` (LR-ASPP) or `fade` (gradual change of
crop allocation). `tag` refers to a group of jobs. `design` in
`summary.csv` refers to a balanced comparison; the same reader fit
can enter several comparisons.

## Example: a single score from integer counts

Run this from the package root:

```python
import csv
from pathlib import Path
import numpy as np

root = Path("results")
with (root / "scores.csv").open(encoding="utf8") as f:
    t = next(r for r in csv.DictReader(f)
             if r["item"] == "B004_000/u/graft" and r["scan"] == "B")
i, n = int(t["start"]), int(t["planes"])
with np.load(root / "counts.npz", allow_pickle=False) as a:
    sections = a["sections"][i:i+n]
cm = sections[:, 1:65].reshape(n, 8, 8).sum(0, dtype=np.int64)
tp = np.diag(cm)
iou = 100 * tp / (cm.sum(0) + cm.sum(1) - tp)
five = iou[3:8].mean()
assert np.isclose(five, float(t["oil5"]))
print(sections[:, 0], five)
```

### Scoring arrays and units

`counts.npz` stores 194,880 section predictions as counts rather than
full images. `sections` has 80 columns:

- 0: native slice index;
- 1:65: eight-by-eight confusion matrix, reference rows and predicted
  columns, flattened in row-major order;
- 65:80: five rows of three component counts (reference, predicted,
  matched) in ascending label order, also row-major.

`zones` has one entry per row of `scores.csv` in that same order.
Each entry contains three 8 × 8 matrices, for the first layer, second
layer and all other pixels relative to the reference oil boundary.
They sum to the full matrix. Class order is exterior, rock, water, film,
corner, droplet, column, cluster. The evaluation pools counts over
sections **before** computing ratios.

`oil5` and `all8` are mean IoU in percent; `oil` merges the five oil
types. `type_accuracy` is the percentage of correct types among pixels
both maps call oil. `f1_macro` averages per-type component F1 in
percent, matching four-connected components of the same type on each
section at IoU strictly above 0.5. A type absent from the reference is
omitted from the corresponding macro average. All five are present in
each primary test stack.

`measured_*` and `estimated_*` give each type's percentage of oil in the
reference and prediction. `profile_tv` is half the sum of the absolute
differences (100 when no oil is predicted). `area_pp` is predicted minus
reference oil fraction of all pixels; `fluid_pp` uses the water-plus-oil
area of each map as denominator. Both use percentage points. `oil_bias`
is the relative change in oil area in percent. `abs_*` is taken per
evaluation before averaging. The `error_*` components partition the
five-type IoU shortfall into missed oil, spurious oil and typing errors.
See [diagnosis.py](analysis/diagnosis.py) for denominators and distance
bands.

## Results across draws

| File | Use |
| --- | --- |
| `summary.csv` | Balanced means and selected standard deviations. `unit` = P, B, W or mean; `ct_unit` is the intensity scale. |
| `contrasts.csv` | Paired estimates and tests. `family=typing` is primary. Filter on `metric` as well as `arm` for the diagnostic family. |
| `differences.csv` | One paired difference per block and contrast, with the three rock differences beside it. |
| `by_core.csv` | Within-rock effects for the same sets of draws. |
| `depth.csv` | Repeat the primary scores after leaving out each consecutive quarter of test depths. |
| `transfer.csv` | Same-scan and other-scan evaluations with the reader and scaling fixed on the first 12 draws. |
| `shift.csv` | Phase medians, clipping frequencies and merged-oil recall per source, scan and draw. |
| `run.json` | Study identifier and execution metadata for the main grid. |

In `scores.csv` and `summary.csv`, `n` means labelled sections per
support. In the contrast tables it means matched blocks. A contrast is
**method minus arm**. `direction` is +1 if higher values are preferable
and −1 for discrepancies. It does not change the sign of `mean`.
`win` and `loss` count positive and negative differences as stored;
a negative value favours the method for lower-is-better measures.
The 95% intervals are pointwise. `bootlo` and `boothi` are percentile
bounds for resampled blocks. `p_holm` adjusts paired t tests within
each family; `sign_p_holm` separately adjusts the exact sign tests.
Neither the 56 neighbouring sections nor individual pixels are treated
as independent training trials.

## Following a training pair

- `coverage.csv`, `support_profiles.csv`, `libraries.csv`: training-pool
  reuse and inventory of eligible oil profiles. `stacks.csv`,
  `section_truth.csv`, `reference_types.csv`: scan-level and section-level
  composition and oil contacts.
- `templates.csv`: one row per relocated layout on the primary four-section
  supports. `donors.csv` counts placements by type. `layout_id.csv` contains
  fingerprints; `retention.csv` and `sampling.csv` summarize donor reuse,
  contact bands, crop cuts and noise restriction. `lattice.csv` counts
  donor pixels reaching a strided supervision grid before random cropping.
- `fitspace.csv`: one row per draw, rock and oil type. Of `profiles` eligible
  outlines covering `source_pixels` oil sites, `shape` and `shape_pixels`
  count those that fit somewhere on at least one of the three other
  sections with all oil in pre-existing fluid and the first ring inside
  the specimen. `contact` and `contact_pixels` also require matching every
  solid/fluid contact. Old water and oil sites are interchangeable.
  The search permits all square symmetries and translations, one profile
  at a time, irrespective of other placements. Run
  `python analysis/fitspace.py --test` to check the bitwise matcher
  against a pixel loop, or add `--root DATA --tables DIR` to recompute
  the 900 rows in a separate analysis folder containing `donors.csv`.
  The fluid shares in the same table use water plus oil area divided
  by all non-exterior area, pooled over support or auxiliary images.
- `contours.csv`: one row per source, draw, oil type and field (eligible
  support or layout). `mode` is the commonest contact phase on all support
  faces (1 rock, 2 water). `mixed` counts profiles touching both phases,
  `differ` those deviating from the mode at any face. `changed` counts
  such faces, not distinct rim sites. On the reduced grid, `lost`,
  `split` and `linked` count missing profiles, fragmented profiles and
  profiles touching another native component of the same type. `both`
  counts the overlap of the latter two; `separate` is a surviving
  single, unlinked piece. These describe the grid before cropping.
- `tolerance.csv`: profiles grouped by support, type, number of distinct
  rim pixels and the smallest number that change rock–fluid status in a
  shape-compatible pose. A count of −1 means no such pose exists.
  Exclude those rows from the numerator at every tolerance. Pool
  `source_pixels` for groupings with at most a specified fraction of rim
  changes to get the movable area. The 0% and 100% endpoints agree with
  the contact and shape columns of `fitspace.csv`, respectively.
  `python analysis/tolerance.py --test` compares pose costs with a
  sliding-window enumeration, and `python analysis/tolerance.py` rebuilds
  the curves from these grouped numbers without any images.
- `fits.csv`: `support_*` counts measured pixels, `aux_*` counts pixels in
  generated pairs, `seen_*` counts labels entering the reader loss after
  cropping and transforms. The scale for each fit is `rock` and `unit`.
  `placement`, `oil_geometry`, `views_digest` and `reader_digest` identify
  layouts, masks, training images and final reader weights respectively.
  A blank generator field does not mean the reader went untrained.
- `learning.csv` gives `start` and `steps` per fit in `learning.npz`.
  `exposure` has eight label counts per update, `trace` two values:
  loss and pre-clipping gradient norm.
- `views.json` records the locations and identifiers of the illustrated
  examples. `reuse.csv` measures changes at repeated donor coordinates.
  `levels.csv` compares the grey-level corrections on the same free
  proposal. These are first-draw image analyses, not extra reader trials.

### CT and label distributions

Use `hist_index` from `fits.csv` or `interfaces.csv` to select training
histograms in `counts.npz`. `reference_index` points into `reference.npz`,
which stores test-stack histograms on the corresponding support scale.
The latter is computed for analysis, not used to fit either network.
The arrays below omit the leading histogram index:

| Field | Remaining shape | Counts |
| --- | --- | --- |
| `gray` | 8 × 257 | Intensity by class |
| `edge` | 3 × 5 × 257 | First edge, join, midpoint deviation, by oil type |
| `faces` | 5 × 2 × 3 | Oil type, immediate neighbour (rock, water), next site (rock, water, oil) |
| `ray` | 16 × 257 | Absolute increments along outward paths while in non-oil material |
| `spatial` | 7 × 3 | Rock–rock, mixed, fluid–fluid pairs at lags 1, 2, 4, 8, 16, 32, 64 |

The histogram spacing is 1/32 support unit. `gray` spans [−4,4];
absolute differences span [0,8]. `join` allows oil re-entry at step 2;
the outward `ray` stops before re-entry. `interfaces.csv` reports
Wasserstein distances in support units and `faces_tv` in percentage
points. See [interfaces.py](code/interfaces.py) and [geostat.py](code/geostat.py).

### Frozen reader diagnostics

`intensities.npz` stores aggregate counts on the unscaled integer axes
of the ten stacks in `stacks.csv`. The keys join the role and scan,
for example `evaluation_B`. Each row of a histogram refers to exterior,
rock, water or oil, in this order. `analysis/shift.py` applies each
source scale to the evaluation intensities at native resolution, before
spatial pooling. The `*_level` columns give medians in source units.
`oil_at_low` and `oil_at_high` are percentages of all reference oil
pixels mapped to −4 or +4; `low` and `high` refer to all pixels
inside the specimen. Each reader's oil recall, fraction called rock
and fraction called water use all reference oil pixels as denominator.
The balance, if any, was assigned to exterior.

The scan-shift counts are retained as auxiliary run records. The
augmentation comparison on a different rock uses a source generator
and a fresh target segmenter (offsite.csv), not these U-Nets.

Within `views.json`, `displayed_training_pixels` counts oil in the
host window, the rearranged window and their overlap. The two
`from_` entries count new oil sites on rock and water in that host.
The four method keys count how many vacated oil pixels became rock.
These are local illustrations, not averages over the whole specimen.

## Conditioning

`factor.csv` and `factor.npz` contain 396 fits, aligned by row.
The four conditions are: neither cue (`graft_oil_free`), the rim
alone (`graft_free`), levels alone (`graft_oil`), or both (`graft` in
the main experiment). All retain the oil contour, distant host and
eight-pixel edit. The "level" factor includes the residual, the
corresponding noise law and the projection. This is not a claim about
one of those operations alone. Support, placement, target oil labels
and label exposure by update agree across the four cells.

Run `python robust/conditioning.py` with the extracted tables to
recover oil-type mIoU from the 56 confusion matrices per fit and
profile F1 from `objects`. `tape` stores label counts by update,
`gray` the class histograms and `faces` the three-site material counts.
Use the main `reference.npz` for the measured reference. Both extra
table bodies are generated by `python art/resources.py --only factor`.

In order 00, 10, 01 and 11 (rim, levels), the four contrasts are:
11−00, 11−01, 11−10 and (11−01)−(10−00). Apply each to the three
specimens, then average the differences equally within each of
the 44 blocks (16–59). The interval is the average across blocks
plus or minus the sample standard error times the Student quantile
at 1−0.05/(2×4), with 43 degrees of freedom. The four intervals have
joint 95% coverage under the paired model by Bonferroni. They are
separate from the primary family.

## Extra controls and cost

`texture.csv`, `offsite.csv`, `offset.csv`, `repeat.csv`, `interventions.csv` and `chain.csv` contain the six separate
sensitivity experiments in [EXPERIMENTS.md](EXPERIMENTS.md). The matching
NPZ files retain their counts.
In `repeat.csv`, reader codes `one` and `two` denote one or two
distinct renderings per oil layout. Both use the main U-Net. The
`hashes` array in `repeat.npz` has shape (72, 2, 8). The first set of
eight SHA-256 fingerprints in each row corresponds to these auxiliary
pairs, the second to the original matched eight-layout run. The first
four fingerprints agree exactly. Run `python robust/multiplicity.py`
to check these identities, exposure, scores and the paired change.

The three rows per support in `interventions.csv` use the same generation
weights as the matching `graft` row in `fits.csv`. `dominant` assigns the
commonest contact phase to the rim during sampling; `rim_pixels` counts
the changed sites. `terminal` projects only the final update. `local_q`
uses Q at each step without changing the trained representation. In
`interventions.npz`, `cm`, `objects`, `tape` and `edge` retain
the 56 section counts, profile matches, 900 training batches of class
exposure, and the three 5 × 257 path histograms, respectively. Compare
to the reference with `python robust/restrict.py`.

For `chain.csv` and `chain.npz`, use
`python robust/restrict.py --lengths`. The four controls per support
use the same count arrays as the rim/projection checks. `calls` is the
number of denoiser evaluations per image. `inputs_sha` links the four
initial inputs to the same full-resolution noisy tensors, conditions
and time channels. `replay_sha` identifies the regenerated reference
pairs. The first length processed on a fresh support also incurs the
cost of verifying the 20-step rendering. These are not runtime trials.

The files `timing.csv` and `timing_env.json` describe
isolated reruns, distinct from wall times while training multiple jobs.
Time and memory come from the first draw on each specimen, once for
each of the six conditions at 900 reader steps and the three conditions
at 2,000 steps (27 timed runs after warm-up). The cost table puts these
beside oil-type mIoU from the first eight draws of the corresponding
conditions in the original experiment. No timed replay contributes an
additional score or an independent draw.

## Artwork and tables

| Output | Source under `art/` |
| --- | --- |
| Figures 1–2 | `fields.py`, `trajectory.py`, then `flow.py` and `contrast.py` |
| Figures 3 and 6 | `paired.py` and `benefit.py`, using the numerical tables |
| Figure 4 | `distribution.py`, from the per-section counts. Its CSV includes all six training conditions. Recall pools correct calls over reference pixels, precision over predicted pixels, across all 60 draws for each specimen and class. |
| Figure 5 | `increments.py`, using both fields and statistics |
| Supplementary Figures S1–S3 | `plates.py`, `repetition.py` |
| Supplementary Figure S4 | `wall.py --root DATA`, using the four measured sections in draw 0 per specimen |
| Editable LaTeX table bodies | `cells.py`, `evidence.py`, `notes.py`, `resources.py` |

The [experiment guide](EXPERIMENTS.md) gives the wrapper commands in order.
Only the plots with CT examples require the measured data to regenerate.
