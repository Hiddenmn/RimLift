# Experiment guide

All commands start in the directory containing `rerun.py`. See
[README](README.md) for environments. Use fresh output names. The named
scans require [the CT and label sources](code/DATA.md); your own scans
do not. Only the nine planned groups below contribute to the planned
hypothesis tests.

## New support

A support is the labelled training set used to fit **both** the
augmentation model and the reader. The standalone augmentation command
below fits **only** the augmentation model, then writes new training
pairs. It needs no reader or evaluation data.

Create a NumPy archive with arrays `ct` and `mask` of shape `(N,H,W)`.
The arrays must be registered. Use the same resolution and grey-value
convention for all sections. Example with already prepared arrays:

```python
import numpy as np

# greys: N single-channel sections. ids: integer class indices at the same pixels.
np.savez_compressed("support.npz", ct=greys, mask=ids)
```

- CT: uint8, uint16, or finite floating point in [0,1]. Integer CT is
  divided by the maximum of its dtype. Keep the same scale across sections;
  do not renormalize each section independently.
- Mask: integer 0 exterior, 1 rock, 2 water, 3 film, 4 corner, 5 droplet,
  6 column, 7 cluster. These are section labels, not 3D body identities.
- Size: 1–64 sections of at least 96 × 96 pixels, fewer than 2³¹ entries
  in each array. GPU memory also limits the practical size. The study
  uses sections of about 1,000 × 1,000 pixels.
- The example interface requires oil on each section and rock and water
  somewhere in the support. Use sections with abundant non-oil background
  and several intact profiles. Eligible donors are four-connected regions
  of a single oil type with ≥2 pixels, clear of the image border and with
  an immediate rim of rock or water. The host must have room for transformed
  donors and their rims. If a type is absent it cannot be synthesized.

Train and sample on a BF16-capable CUDA device:

```text
python use/augment.py --support support.npz --fit --device cuda --count 8 --seed 321 --out new_fit
```

Reuse the same weights with a fresh layout and sampling seed:

```text
python use/augment.py --support support.npz --weights new_fit/generator_graft_rim_tube_8_12_0.pt --device cuda --count 8 --seed 322 --out new_views
```

Add `--preview` to either command to plot the first four pairs, or all
pairs if fewer. Each page uses one CT window from its host (the 0.2nd
and 99.8th percentiles inside the specimen). It checks that the reassembled
copy and the diffusion sample agree at every oil pixel and on its adjacent
material labels. The preview reads the layouts already generated in memory;
it does not alter the pairs or make additional training examples.

Here `--count` is the number of auxiliary pairs (1–256), not the
number of copies per source. Hosts cycle through the support; if
there are more hosts than requested examples a spaced subset is used.
The donor library always comes from the supplied support. The unsigned
8-bit masks in `pairs.npz` retain the oil labels. The predicted
rock/water labels outside their immediate rims are synthetic targets.
Check the pairs before using them on a different imaging system.

### Feeding the pairs to a segmenter

Use the **same** intensity transform on all measured training and evaluation
sections. The new `ct` values in `pairs.npz` already use this scale.
For measured CT `x` in [0,1] and the `scale` fields saved in `pairs.json`:

```python
import json
from pathlib import Path
import numpy as np

s = json.loads(Path("new_fit/pairs.json").read_text(encoding="utf8"))["scale"]
measured = np.clip((x - s["rock"]) / s["unit"], -4, 4).astype("f4")
with np.load("new_fit/pairs.npz", allow_pickle=False) as pairs:
    auxiliary, labels = pairs["ct"], pairs["mask"]
```

Do not multiply by `polarity` or quantize the generated fields back to
8 bits. The primary reader samples three measured and three auxiliary
crops per update. Our measured-only control has six measured crops and
the same number of updates. At inference the reader takes only a CT image.

## From an outline to a training pair

Follow the call to `graft.generate(bank, ())` in [use/augment.py](use/augment.py).
The experiment key `graft` means RimLift. Two names for the same sets
occur in the paper and code: a **rim** is the first ring of material
labels, while a **band** (`tube`) includes two grid steps around the
oil. Several profiles can share a band.

| Operation | Entry point | Quantity to follow |
| --- | --- | --- |
| Choose profiles | [supply.py](code/supply.py), `Bank.recompose` | Passes load 2 and power 0.5 to [canvas.py](code/canvas.py). These override the lower-level defaults. |
| Carry the CT levels | [graft.py](code/graft.py), `prepare` | `u` is $Eb$. The oil pixels in each band determine one mean. The fixed CT samples are copied outside the edit. |
| Train on windows | [fibre.py](code/fibre.py), `marginal` | `sizes` counts all oil pixels in each group; `obs` counts the ones in the current window. |
| Start the reverse process | [graft.py](code/graft.py), `Graft.decode` | `orth` centres the initial CT noise on oil only, implementing $Q$ after masking. |
| Correct each prediction | [contact_path.py](code/contact_path.py), `Lift.sample` and `Lift.extend` | Once the fixed residuals are zero, subtracting `op.extend(op.sample(...))` implements $P$. It shifts oil and neighbours together. |
| Restore the labels | [graft.py](code/graft.py), `generate` | Add the CT levels at the end of decoding. Use the water field only at unknown sites. The five oil types come from the layout. |

[analysis/selftest.py](analysis/selftest.py) checks these operations on
small arrays, including a change of the unobserved inputs and a permutation
of intensities within each oil group. No scans or trained networks are needed.

## Repeating the study

After preparing `DATA`, choose an output directory **outside** `DATA`.
The directory must also be separate from the included `results`.
Combine the two [RimLift label layers](ANNOTATIONS.md) with
`python use/labels.py --archives INPUT --out DATA` if the masks are
not yet in place. List the commands before running them:

```text
python rerun.py full --root DATA --out experiment --dry-run
python code/protocol.py code/recipe.json code/lock.json
python analysis/inventory.py
python analysis/selftest.py
```

### Small reproduction

```text
python rerun.py gallery --root DATA --out gallery
```

This checks all 1,424 input pairs and fits 48 readers: the six primary
methods and ten mechanism comparisons, on draw 0 of P, B and W. It
reconstructs the CT examples for Figures 1, 2 and S1–S4. Figure 5
combines images with summary statistics and needs the full experiment.
The gallery has no inferential results.

For a single matched example, use an independent output such as `mini`
and run the same command first with `--list`, then without it:

```text
python code/runner.py --root DATA --recipe code/recipe.json --lock code/lock.json --out mini --cores B --draw 0 --tag transfer --arms d4 layout graft --list
```

This is the measured-only / direct-copy / RimLift comparison in
Bentheimer. Subset checks are for tracing one example, not for estimating
the primary effect.

### Reading the feature maps

The six maps in Fig. 1 come from one full-section forward pass, immediately
after update 15 and before update 16. The hooks in `art/trajectory.py` record
the outputs of the three encoder blocks, the middle block and both decoder
blocks. The same 128 by 128 field in Bentheimer section 173 starts at row 464,
column 480 (zero-based). At strides 1, 2 and 4 it covers 128, 64 and 32
pixels per side. The plots show the root mean square over channels, with
a single logarithmic colour scale from 0.1 to 2.5. The CT display window
is shared by all snapshots. The local files `blocks.npz` and `blocks.json`
link the activations to the recorded model and trajectory. Run the gallery
command above to regenerate these arrays locally. The strips below the maps
follow row 64 of that crop from initialization to the last update. The material
strip uses one colour for all oil and the sign of the water field at free sites.

### Reading the comparisons

Figure 3 uses one point per matched draw, averaged over the three specimens.
The densities summarize these 60 points; the intervals use the paired differences
themselves. Each off-diagonal entry in Figure 4 divides a misclassification
count by the total number of pixels of that reference type, including correct
and missed pixels. Counts are pooled over fits within each specimen.

Figure 5 takes the centre of the training examples in Figure S1. The distances
below the images and in the curves use all 60 draws. Figure 6 uses the first
eight draws. Its transfer matrix compares a local fit (diagonal) or a frozen
generator from another rock (off diagonal) with the same local copy control.
Every segmenter in that matrix trains on the target rock.

### Interactive walkthrough

Use the gallery to follow one field through the 20 reverse steps in
Fig. 1. Run the following with DATA and gallery pointing to the same
two folders as in the gallery command:

```text
python art/walkthrough.py --root DATA --runs gallery/main --fields gallery/fields/B --out gallery/RimLift.html
```

Open the local HTML file, select English if needed and use Replay or the
slider. The overview shows eight label layouts, and the enlarged field
compares the first layout with direct copying and the measured host.
Pick an oil pixel to see the profile in its original and placed orientations.
The viewer contains data excerpts and generated crops; keep it with the inputs.

### Full reproduction

```text
python rerun.py full --root DATA --out experiment
```

The command runs tasks in series. The original training grid was divided
between two processes by even and odd draw, so time taken on a single
GPU can differ. Only the separate timing experiment uses isolated
single-process measurements. Allow space for intermediate files,
including example tensors, first-draw weights and count arrays.
No external tracking account or remote execution service is required.

| Group in `code/recipe.json` | Draws (zero-based) | Reader fits | Purpose |
| --- | ---: | ---: | --- |
| transfer | 0–11 | 216 | Six primary methods; also test the same trained readers on other scans |
| primary | 12–59 | 864 | Six primary methods; completes the 60 matched blocks |
| generators | 0–15 | 480 | Ten variants of conditioning, sampling and projection |
| alternatives | 0–9 | 480 | Sixteen additional controls |
| sensitivity | 0–7 | 168 | Loading, donor selection, crop and edit widths |
| budgets | 0–7 | 288 | One, two, eight and sixteen labels; reuse four-label results from the main comparison |
| readers | 0–7 | 288 | Native resolution, longer training and two other architectures |
| dose | 0–11 | 144 | Four methods at fourfold requested oil area |
| schedule | 0–7 | 48 | Fading allocation of auxiliary crops |

The 2,976 planned fits reuse the same 276 rock–draw–budget combinations.
These represent 275 distinct support sets. W001_005 and W001_007 both
selected Ketton section 513 with different seeds. None of the four-section
draws has a duplicate set of four within the same rock.
The first 12 four-label draws are part of the 60, not extra test cases.
Tests on this grid use the family definitions in `code/recipe.json`.
The six descriptive checks below add 408 fits on existing supports:

| Files under `robust/` | Reader fits | What changes |
| --- | ---: | --- |
| `plan.json`, `sensitivity.py`, `texture.py` | 48 | Fill the holes left by the original oil using exemplar texture in the direct-copy control |
| `portability.json`, `portability.py` | 48 | Use a fixed generator from a different rock with four labelled target sections and fit a fresh reader |
| `offset.json`, `offset.py` | 72 | Shift measured and auxiliary pairs before reducing the label grid |
| `repeat.json`, `repeat.py` | 72 | Repeat one pair per host or sample its CT and the surrounding rock and water a second time |
| `intervene.json`, `intervene.py` | 72 | Hold the fitted denoiser fixed and change rim materials, projection range or timing at inference |
| `chain.json`, `chain.py` | 96 | Vary the number of velocity evaluations (1, 5, 10, 40) on the same initial tensors and weights as the 20-step reference |

For the views-per-layout comparison, keep slots 1–4 of the original eight pairs,
one per host. For each host, fill its second slot either with exactly
the same image and mask (copy or RimLift) or with a second RimLift
sample on that same arrangement of oil and its rim. These three
conditions see the same oil labels even at the crop level. Compare
them with the original eight-layout fits on exactly the same supports.
Here the number of positions in the training pool remains eight.
The number of distinct pairs can be four or eight. The eight-layout
condition changes donor selection and position, not just CT.

The rim and projection checks keep the trained generator, intensity field,
initial noise and eight oil layouts the same. A uniform rim uses
the majority of rock and water contacts on the measured support alone.
In the projection variants, the CT residual on the fixed background
stays zero at every step. The last-step projection is applied to a
sample from the regular model, not from an unconditioned one.
Run `python robust/intervene.py --root DATA --check` to verify the
geometry and the order of masking on CPU.

Run `python robust/chain.py --check` for the sampler-length plan.
For every support it regenerates the eight 20-step image and label
pairs and checks their digests against the main bank on collection.
The four additional lengths reuse the model and the noisy starting
fields. The segmentation schedule is 900 updates for all lengths.
The 20-step scores and the direct regression scores are taken from
the original runs on the same eight supports per specimen.

### Crossing the two sources of conditioning

The separate `robust/factor.json` comparison uses blocks 16 to 59.
It was specified after looking at some of the first 16 ablation blocks
and before computing those later blocks. It does not change the main
plan. These are further support draws on the same specimens and the
same test sections. The 132 original RimLift fits supply both rim labels
and oil levels. For the three other combinations, `robust/factor.py`
adds 396 fits on the same layouts, one new generator and reader per fit.
The conditions and update counts are those of the original program.
Use `python robust/factor.py --root DATA --check` to test the information
supplied in all four cells without fitting. See the [contrast definitions](RESULTS.md#conditioning)
for the four changes and their simultaneous intervals.

Overall the experiment includes 2,976 planned fits, 408 descriptive
sensitivity fits and 396 fits for the conditioning comparison (3,780
reader fits). Replaying a fit or using it for a new evaluation does
not add a fit to that count.

The timing routine repeats existing training conditions, not new draws.
See the [result dictionary](RESULTS.md) for units and filenames.

### Resume or collect

```text
python rerun.py full --root DATA --out experiment --resume
python rerun.py collect --root DATA --out experiment
```

Use `--resume` with the same stage, data, source, environment and output
folder. Use `collect` on a finished full directory; this verifies the grid
and rebuilds the analyses and figures. The latter still needs CUDA to
replay the illustrated diffusion trajectory and will run the isolated
timing experiment if its table is missing. For just statistics and
numerical tables without CTs, use `python reproduce.py --full check`.

`experiment/main/runs/` holds one subdirectory per training task.
`experiment/results/` contains the rebuilt numerical records;
`experiment/tab/` and `experiment/figures/` contain the typeset table
bodies and artwork. The included `results/` is never the output of
these rerun commands. Do not edit the locked source to change a
parameter within a run. Use a new directory and a separate protocol
for a new experiment.
