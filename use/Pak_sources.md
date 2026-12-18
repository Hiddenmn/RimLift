# Pak CT: exact working planes for RimLift

This companion contains the **filtered CT inputs** used in the experiments,
not generated images, original radiograms, masks, unfiltered reconstructions
or a complete scan. It contains no Bentheimer or Ketton images.

The images derive from the carbonate measurements of Tannaz Pak, Nathaly
Lopes Archilha, Iara Frangiotti Mantovani, Anderson Camargo Moreira and
Ian B. Butler (2019). Please cite both the
[Scientific Data description](https://doi.org/10.1038/sdata.2019.4) and
[Figshare collection, v1](https://doi.org/10.6084/m9.figshare.c.4190738.v1)
when using these measurements.

## Stages, original records and rights

| Folder | Acquisition | Reconstructed source | Related filtered deposit |
| --- | --- | --- | --- |
| P | WI | [WI-Reconstructed](https://doi.org/10.6084/m9.figshare.6950030.v1) | [WI-Filtered](https://doi.org/10.6084/m9.figshare.6959321.v1) |
| A | Oil | [Oil-Reconstructed](https://doi.org/10.6084/m9.figshare.6960155.v1) | [Oil-Filtered](https://doi.org/10.6084/m9.figshare.6962618.v1) |
| N6 | NPI-006 | [NPI-006-Reconstructed](https://doi.org/10.6084/m9.figshare.6954650.v1) | [NPI-006-Filtered](https://doi.org/10.6084/m9.figshare.6957419.v1) |
| N12 | NPI-012 | [NPI-012-Reconstructed](https://doi.org/10.6084/m9.figshare.6954662.v1) | [NPI-012-Filtered](https://doi.org/10.6084/m9.figshare.6957428.v1) |

The collection record lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
DataCite records for the individual volumes linked above list
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
The original data providers do not endorse this application. These
credits do not extend the collection or item terms to other research
materials. Retain the source citations, credits and processing note.

## Image preparation

These are the study's non-local means exports (Avizo 9, 8-bit).
The TIFF names retain the numerical index of the working export. A
fresh filter run or a related public filtered volume need not have the
same bytes. Use the pixel digests to check a proposed substitute.
When preparing the companion we selected 498 planes, retained the native
1024 × 1024 grid and byte values, replaced filenames and re-encoded
one channel per TIFF without the original file metadata. There was
no rescaling or resampling for this archive. The voxel pitch is 13.25 µm.

The 400 WI planes numbered 120–519 are the candidate training pool,
not the number of annotated planes used to fit any one model. The WI
test planes are 12–67. Each other scan contributes only the 14 test
planes 12, 16, …, 64. The checksum in Pak_pixels.csv covers each plane
as 1,048,576 row-major unsigned bytes, not the encoded TIFF.

## Use

Verify the companion against the independent manifest in the research
package with `python use/exports.py --check RimLift_Pak_inputs.zip`.
Extract its four image directories into a fresh DATA directory, alongside
B, W and WM once those are staged. Obtain the indexed masks separately as
described in the package's code/DATA.md. Point ROCK_CT to DATA.
