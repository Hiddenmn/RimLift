# CT volumes and eight-class labels

Two routes are available. **Analysis** uses the exported integer counts,
histograms and fit table. It requires no scan or annotation downloads.
**Retraining** uses the native image–mask pairs listed in `pixels.csv`.
The generator and reader use the same support. No generated pair is an
additional expert annotation.

## Origins and attribution

| ID | Source volume | z convention | Rows × columns, stored values |
|---|---|---|---|
| P, A, N6, N12 | Pak et al. [Figshare, v1](https://doi.org/10.6084/m9.figshare.c.4190738.v1): WI, Oil, NPI-006 and NPI-012 respectively | integer after `.filtered` in prepared TIFF name | 1024 × 1024, uint8 |
| B | Jackson, Lin & Krevor [DRP-229](https://doi.org/10.17612/KT0B-SZ28), [Core 1 ROI](https://digitalporousmedia.org/published-datasets/drp.project.published.DRP-229/digital_dataset/62b98ecf-19b4-4945-b150-47d5c3141b10), `Core_1_imbFo0_3_45_zoom.raw` | zero-based image index in the raw CT file | 1014 × 992, little-endian uint16 |
| W | Scanziani, Singh & Blunt [DRP-167](https://doi.org/10.17612/P7HT11), [Ketton WF1 base](https://digitalporousmedia.org/published-datasets/drp.project.published.DRP-167/digital_dataset/d3fadda3-56db-448c-aa8c-9b354621042f), `WF1_base_1030x1033x1000_16bu.raw` | zero-based image index | 1033 × 1030, little-endian uint16 |
| WM | [Same dataset, WF1 middle](https://digitalporousmedia.org/published-datasets/drp.project.published.DRP-167/digital_dataset/395e9005-3dfe-4b89-bda6-14562605d6b2), `WF1_middle_1030x1033x1000_16bu.raw` | zero-based image index | 1033 × 1030, little-endian uint16 |

The Pak collection lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The corresponding reconstructed and filtered volume records list CC0 1.0.
See [volume-level credits and preparation](../use/Pak_sources.md).
DRP-229 and DRP-167 identify [ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/).
Follow each provider's terms for the database and its contents. The
authors' eight-class annotations are a separate [CC BY 4.0 release,
PoreMorph v0.1.0](https://github.com/Hiddenmn/PoreMorph/releases/tag/v0.1.0).
The original CT data do not come with these five oil-type annotations.
Cite the scan providers and credit the annotation authors when reusing
the resources. This software does not grant rights to any of those data.

Only P, B and W supply training sections. `pixels.csv` covers all 400
possible training sections in each, not just the subset selected in a
particular run. Evaluation uses 56 sections per core; additional scan
comparisons use 14 planes apiece. The earlier annotation release's
train/validation/test metadata are not the partition for this study.
See `cohort.py` and `supports.csv` for the exact sampling rule and draws.

## Labels

Download [PoreMorph_labels_v0.1.0.zip](https://github.com/Hiddenmn/PoreMorph/releases/download/v0.1.0/PoreMorph_labels_v0.1.0.zip)
(358,509,701 bytes; SHA-256
`4944b9b19c58e64b61daac01aadadc65f7d7af9be82de422fe72b55b3fd972dc`).
Set `ROCK_LABEL_ZIP` to the path of this ZIP without extracting it.
`corpus.py` checks the digest and selects entries by the native scan
ID and section number. The alternative is to leave this variable unset
and place 8-bit indexed masks at `DATA/<scan>/<z:04d>_mask.png`.
Class values are 0 outside, 1 rock, 2 water, 3 film, 4 corner, 5 droplet,
6 column and 7 cluster. Read palette images as indices, never as RGB
or luminance. Do not use an offset from a provider's original phase
segmentation to index the eight-class masks.

## Preparing the CT pixels

Start a separate DATA directory. The public software and results do not
include any CT planes. The optional author copy of the 498 filtered Pak
exports is known as `RimLift_Pak_inputs.zip`. If you have this separate
copy, keep the P, A, N6 and N12 folders intact. From the package root:

```text
python use/exports.py --check RimLift_Pak_inputs.zip
python -m zipfile -e RimLift_Pak_inputs.zip DATA
```

Stage the native B, W and WM volumes with the first three commands below.
Run them from the package root. The remaining four commands are alternatives
for users with their own matches to the filtered Pak exports; skip them if
you used the companion.

```text
python code/import_ct.py B --raw INPUT/Core_1_imbFo0_3_45_zoom.raw --out DATA
python code/import_ct.py W --raw INPUT/WF1_base_1030x1033x1000_16bu.raw --out DATA
python code/import_ct.py WM --raw INPUT/WF1_middle_1030x1033x1000_16bu.raw --out DATA
python code/import_ct.py P --folder INPUT/WI --out DATA
python code/import_ct.py A --folder INPUT/Oil --out DATA
python code/import_ct.py N6 --folder INPUT/NPI-006 --out DATA
python code/import_ct.py N12 --folder INPUT/NPI-012 --out DATA
```

Omit `--out` for read-only verification. For an existing export with
names such as `0124_ct.tif`, add `--pattern "{z:04d}_ct.tif"`.
`--role support` restricts a check to the training pool.

**Pak preparation matters.** These are the authors' non-local-means
filtered 8-bit TIFF exports (Avizo 9), not the raw Figshare array.
The original names include `WI-Reconstructed0000.filtered123.tif`
and `Oil-Reconstructed.filtered123.tif`. The older
[preparation catalogue](https://github.com/Hiddenmn/PoreMorph/blob/main/code/main_raw_preparation.json)
also specifies these images. If a fresh export differs, use the matching
prepared TIFFs in the companion to reproduce Pak exactly. Do not pass
an unfiltered volume as the prepared scan. The B and W series use
the unfiltered native integer planes specified above.

## Checking the pairs

Set `ROCK_LABEL_ZIP` as above (or stage separate masks). For example,
in Windows PowerShell, with paths relative to the current folder:

```powershell
$env:ROCK_LABEL_ZIP = (Resolve-Path "INPUT/PoreMorph_labels_v0.1.0.zip").Path
python code/corpus.py --root DATA
python code/corpus.py --root DATA --manifest code/pixels.csv
```

In a POSIX shell set the variable with
`export ROCK_LABEL_ZIP="$PWD/INPUT/PoreMorph_labels_v0.1.0.zip"`.
The first check lists missing inputs; the second decodes and hashes
each pair. Digest order is row-major unsigned CT pixels (two-byte
values use little endian), followed by row-major one-byte class IDs.
No TIFF tags, palette colours, filenames or array headers enter the
hash. All program outputs use scan IDs and relative filenames.
