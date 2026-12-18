# Oil morphologies and surrounding materials in rock micro-CT

**RimLift annotation subset · v1.1.0** · [Files](https://github.com/Hiddenmn/RimLift/releases/tag/v1.1.0) · [Data preparation](https://github.com/Hiddenmn/RimLift/blob/v1.1.0/code/DATA.md)

The team annotated oil shapes on individual two-dimensional sections. This
subset follows the RimLift section list. Both layers come from the same
original annotations, which the team also used in an earlier study. The
release separates the oil types from the surrounding materials so that
readers can use the five oil types alone.

| Scan ID | Specimen and acquisition | Sections |
|---|---|---:|
| P | Pak carbonate, WI | 456 |
| B | Bentheimer sandstone, Core 1 | 456 |
| W | Ketton limestone, WF1 base | 456 |
| A | Pak carbonate, Oil | 14 |
| N6 | Pak carbonate, NPI-006 | 14 |
| N12 | Pak carbonate, NPI-012 | 14 |
| WM | Ketton limestone, WF1 middle | 14 |
| **Total** | | **1,424** |

P, B and W each include 400 candidate training sections and 56 test
sections. The other four acquisitions provide 14 evaluation sections
each. One training draw selects only four labelled sections per rock.
The release preserves the native grid and section indices. It contains
no measured CT intensities.

## Two files for the same sections

Each archive includes this record, a manifest and 1,424 lossless
single-channel 8-bit PNGs. Read the stored IDs, not display colours.
A filename such as `oil/B/0120.png` means section 120 of B. The matching
material layer is `non_oil/B/0120.png`. The manifest gives the scan, index,
role, rows, columns, path and SHA-256 of the decoded row-major byte array.

- [RimLift_OilTypes.zip](https://github.com/Hiddenmn/RimLift/releases/download/v1.1.0/RimLift_OilTypes.zip):
  **3** film, **4** corner, **5** droplet, **6** column and **7** cluster.
  **0** means any non-oil pixel. This archive alone is sufficient to
  study the five annotated oil morphologies.
- [RimLift_NonOil.zip](https://github.com/Hiddenmn/RimLift/releases/download/v1.1.0/RimLift_NonOil.zip):
  **0** exterior, **1** rock and **2** water. **255** marks a pixel to
  fill from the oil layer. It is not a ninth class.

For retraining, place both archives together. From the RimLift source
root, run `python use/labels.py --archives INPUT --out DATA`, replacing
`INPUT` with the download directory. The program combines the layers and
checks the original eight-class mask hashes in `code/pixels.csv`.
Prepare the CT images separately using the data guide above.

## Annotation credits

Original annotation contributors: **Qisong Zhou, Shu Zhang, Xingjie Zeng,
Biao Ma, Yang Wang, Leijie Pu and Zixi Guo**. The shared annotations were
also released by the [PoreMorph project, v0.1.0](https://github.com/Hiddenmn/PoreMorph/releases/tag/v0.1.0)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
For RimLift we selected the sections listed above, separated the two
layers, changed the file names and encoded the labels as PNGs. Combining
the layers restores the original values at every pixel. The annotation
licence and attribution apply to both layers. Please retain these credits
and indicate any further changes.

The scans are from [Pak et al.](https://doi.org/10.6084/m9.figshare.c.4190738.v1),
[Jackson, Lin and Krevor](https://doi.org/10.17612/KT0B-SZ28) and
[Scanziani, Singh and Blunt](https://doi.org/10.17612/P7HT11).
This work contains information from DRP-229 and DRP-167, available under
the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/).
The scan providers' terms are separate from the annotation licence.
