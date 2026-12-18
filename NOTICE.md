# Resources and attribution

This research package accompanies *RimLift: Contact-aware diffusion
augmentation for segmenting oil morphologies in rock micro-CT*.

The measurements, indexed labels and software have different origins.
The analysis tables are derived measurements, not substitutes for
the CT volumes. We cropped or reoriented profiles, constructed new
label layouts, scaled CT and generated local CT and material fields
for training. `use/augment.py --demo` instead constructs a geometric
test case with no measured pixels.

- Pak et al.: [multiphase imaging collection, version 1](https://doi.org/10.6084/m9.figshare.c.4190738.v1).
  Collection: [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
  The study uses 498 filtered 8-bit planes. The authors' working
  exports are separate from the public code, counts and weights.
  See [source records and changes](use/Pak_sources.md).
- This work contains information from the Digital Rocks Portal datasets
  [DRP-229, Jackson, Lin and Krevor](https://doi.org/10.17612/KT0B-SZ28)
  and [DRP-167, Scanziani, Singh and Blunt](https://doi.org/10.17612/P7HT11),
  available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/).
  Obtain these volumes from their providers.
- The eight-class reference masks come from
  [PoreMorph, release v0.1.0](https://github.com/Hiddenmn/PoreMorph/releases/tag/v0.1.0),
  [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
  Use the [authors' citation record](https://github.com/Hiddenmn/PoreMorph/blob/main/CITATION.cff)
  for attribution. The release scripts read indexed masks. They do not
  redistribute the archive or assign new morphology types to the images.
- The supplied model weights were trained for this study. The software
  dependencies are installed separately and retain their own licences.
  The code implements the methods and experimental adaptations described
  in the article and supplement. See the [data guide](code/DATA.md) for
  exact scan versions, preprocessing and alignment.

No rights in third-party datasets, software or model weights are
conferred by these instructions. Refer to each provider's terms of use.
