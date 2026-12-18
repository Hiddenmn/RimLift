# RimLift

**Contact-aware diffusion augmentation for segmenting oil morphologies in rock micro-CT**

RimLift makes new training examples. The input is a few measured 2D
sections and their eight-class masks. A new arrangement moves each
selected oil profile together with the rock or water labels touching
its contour. The generator draws local CT values and fills in unknown
rock and water. The stored oil types become labels for the segmenter,
not inputs to the denoising network. The segmenter needs only CT at
test time.

## Get the files

Use [RimLift v1.1.0](https://github.com/Hiddenmn/RimLift/releases/tag/v1.1.0).
Choose the files for your task. All four downloads are in this release.

| Download | Contents |
|---|---|
| [RimLift_OilTypes.zip](https://github.com/Hiddenmn/RimLift/releases/download/v1.1.0/RimLift_OilTypes.zip) | Five oil morphologies on 1,424 sections: film, corner, droplet, column and cluster. |
| [RimLift_NonOil.zip](https://github.com/Hiddenmn/RimLift/releases/download/v1.1.0/RimLift_NonOil.zip) | Exterior, rock and water on those sections. Combine with the oil layer for training. |
| [RimLift_Results.zip](https://github.com/Hiddenmn/RimLift/releases/download/v1.1.0/RimLift_Results.zip) | Pixel counts and other measurements for numerical reproduction. |
| [RimLift_Weights.zip](https://github.com/Hiddenmn/RimLift/releases/download/v1.1.0/RimLift_Weights.zip) | Three generators and three U-Nets for the first training draw on each rock. |

[Annotation guide and credits](ANNOTATIONS.md) · [CT preparation](code/DATA.md)
· [Checksums](https://github.com/Hiddenmn/RimLift/releases/download/v1.1.0/SHA256SUMS.txt)

Check out tag `v1.1.0` or extract its source ZIP. Run the commands below
at the source root. With just the two label archives in `INPUT`, rebuild
the original eight-class masks and check all 1,424 pixel hashes:

```text
python use/labels.py --archives INPUT --out DATA
```

This step needs NumPy and Pillow. For numerical analysis, place only
`RimLift_Results.zip` in the source root and run:

```text
python verify.py
python -m zipfile -e RimLift_Results.zip .
python verify.py
```

The second check includes the extracted `results/` files. To check all
four ZIPs in one directory before extraction, run
`python verify.py --companions INPUT`. These checksum checks use the Python
standard library. Keep measured images and working directories outside
the repository.
For the exact Pak inputs see the [preparation notes](code/DATA.md).
[Pak_sources.md](use/Pak_sources.md) describes the authors’ separate
working copy, not an image archive in the software release.
If you have one of the [filtered volumes](use/Pak_sources.md) as a
headerless 8-bit array, first try a read-only pixel comparison such as
`python code/import_ct.py P --raw INPUT/WI-Filtered.raw`.
Use the file's actual path and scan key. Add `--out DATA` only after
all requested planes match. Equal dimensions and filter names alone
do not establish that a file contains the working pixels.

## Choose a starting point

| Task | Command | What you need |
| --- | --- | --- |
| Recount the five primary comparisons | `python reproduce.py` | NumPy, SciPy |
| Rebuild all numerical report tables and the three statistical plots | `python reproduce.py --full check` | Analysis environment; a new output folder |
| Try a tiny augmentation and segmentation exercise | `python use/check_demo.py RimLift_Weights.zip` | Full environment, weight archive, CPU |
| Train from measured data and regenerate the image examples | `python rerun.py gallery --root DATA --out gallery` | CUDA, CT and masks |
| Reproduce all experiments and artwork | `python rerun.py full --root DATA --out experiment` | CUDA, CT and masks, substantially more time |

Run the commands from this directory, without Python's `-O` option.
Neither result path needs CT volumes or weights. The quick command
rebuilds five-type mIoU from confusion counts, checks the 60 matched
draws against the section lists, and prints differences, confidence
intervals, Holm-adjusted p-values and wins. A draw averages three
rocks. These intervals describe training on new sets of sections
of those same specimens.

## Set up an environment

We used CPython 3.12.13. For only the quick command, install NumPy and
SciPy. To check all report tables, use the analysis environment:

```text
python -m venv .venv
```

Activate the environment. In PowerShell, run `.\.venv\Scripts\Activate.ps1`;
on a POSIX shell, run `source .venv/bin/activate`. Then:

```text
python -m pip install -r requirements-analysis.txt
python reproduce.py
python reproduce.py --full check
```

For the example scripts, training or CT-based artwork, also install a
matching pair of PyTorch and Torchvision wheels appropriate to the
machine, then run:

```text
python -m pip install -r requirements.txt
python analysis/selftest.py
```

Training used PyTorch 2.11.0+cu128 and Torchvision 0.26.0+cu128 on a
GeForce RTX 5070. The reader and denoiser training loops require a
CUDA device with bfloat16 support. CPU inference is a float32 example
and uses a different random stream. Results obtained on other systems
can vary. The count-based analyses do not depend on a CUDA version.

## Use the first-draw weights

The companion `RimLift_Weights.zip` contains a generator and a primary
U-Net for each of the three first four-section draws. `use/check_demo.py`
checks all six networks, uses a small artificial input, and removes its
temporary example. To keep your own output, unpack the archive here so
that `weights/index.json` is present. Use a new output directory.

```text
python -m zipfile -e RimLift_Weights.zip .
python use/weights.py
python use/augment.py --demo --count 2 --preview --out toy
python use/segment.py --source B --ct toy/pairs.npz --scaled --out toy/prediction.npy
```

Open `toy/preview.pdf` to see each host, a direct copy and the RimLift
sample in the same grey window. The two augmentations have identical
oil pixels and first-ring labels. The counts under the images refer to
full-resolution masks. The `--preview` switch also works with `--study`
and `--support` (up to four pages). It shows the input field, so keep
previews from private data local.

The exercise tests the interface using simple shapes and the Bentheimer
networks. It is not an accuracy measurement. The output `pairs.npz`
contains the floating-point field `ct` in support units and the indexed
`mask`. `pairs.json` records the input fingerprints, scale, placement
information and statistics on the oil groups. The prediction has class
IDs 0–7. For a measured single-channel TIFF, omit `--scaled`. The
segmenter then uses the saved training scale for the selected source.

To reproduce the original Pak, Bentheimer or Ketton pairs, follow the
[data instructions](code/DATA.md). For example:

```text
python use/augment.py --study B --root DATA --device cuda --out bentheimer
```

This uses the stored support, seed and weights for B004_000 and compares
the eight output fingerprints with the first-draw record. The command
does not segment any test images. See [how to use a new support](EXPERIMENTS.md#new-support).

## Where to look

- [Experiment guide](EXPERIMENTS.md): new inputs, [equations in the code](EXPERIMENTS.md#from-an-outline-to-a-training-pair), matched comparisons and exact commands.
- [Data and attribution](code/DATA.md): CT sources, 1,424 image–mask pairs and the public indexed labels.
- [Result dictionary](RESULTS.md): array shapes, units, identifiers, method names and how to reconstruct the figures.
- [Algorithm](code/graft.py): support-based training and sampling, with [operator](code/contact_path.py), [crop noise](code/fibre.py) and [layouts](code/canvas.py).
- [Evaluation design](code/recipe.json): planned comparisons and statistics. [robust](robust/) holds the separate descriptive checks.

RimLift distributes the annotation layers separately from the source.
Obtain measured CT volumes from the original providers and credit the
scan and annotation contributors as described in [NOTICE.md](NOTICE.md).
