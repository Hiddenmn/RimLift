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
Follow each provider's terms for the database and its contents. The original CT datasets do not contain the five oil morphology labels.
The [RimLift annotation record](../ANNOTATIONS.md) gives the original
contributors, licence and section list for the shared team annotations.
The two label downloads contain no CT data.

Only P, B and W supply training sections. Each contributes a pool of 400
candidate sections and 56 test sections. The four additional scans
contribute 14 evaluation sections each. See `cohort.py` and
`supports.csv` for the exact sampling rule and draws.

## Labels

For oil shapes alone, download
[RimLift_OilTypes.zip](https://github.com/Hiddenmn/RimLift/releases/download/v1.1.0/RimLift_OilTypes.zip).
The PNGs use 0 for any non-oil pixel and retain the five original oil IDs.
For training, also download
[RimLift_NonOil.zip](https://github.com/Hiddenmn/RimLift/releases/download/v1.1.0/RimLift_NonOil.zip).
Place both files in `INPUT`. With NumPy and Pillow installed, run:

```text
python use/labels.py --archives INPUT --out DATA
```

The program checks both downloads, pairs files by scan and section, and
replaces the non-oil layer's 255 values with the corresponding oil IDs.
It verifies the reconstructed masks against `pixels.csv` and writes each
to `DATA/<scan>/<z:04d>_mask.png`. Omit `--out` to verify without writing.
The training IDs are 0 exterior, 1 rock, 2 water, 3 film, 4 corner,
5 droplet, 6 column and 7 cluster. No archive environment variable is
needed. Unset `ROCK_LABEL_ZIP` in shells configured for an older release
before running individual scripts.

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
and `Oil-Reconstructed.filtered123.tif`. If a fresh export differs, use the matching
prepared TIFFs in the companion to reproduce Pak exactly. Do not pass
an unfiltered volume as the prepared scan. The B and W series use
the unfiltered native integer planes specified above.

## Checking the pairs

After staging the masks and CT images, run these commands from the source root:

```text
python code/corpus.py --root DATA
python code/corpus.py --root DATA --manifest code/pixels.csv
```

The first check lists missing inputs; the second decodes and hashes
each pair. Digest order is row-major unsigned CT pixels (two-byte
values use little endian), followed by row-major one-byte class IDs.
No TIFF tags, palette colours, filenames or array headers enter the
hash. All program outputs use scan IDs and relative filenames.
