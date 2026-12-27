# The models and how they were trained

``` r

canobsIA::cia_models()
```

| model            | scale    | backbone      | classes  | F1_D  | F1_F  | F1_DL |
|------------------|----------|---------------|----------|-------|-------|-------|
| tempcnn_couronne | couronne | dinov3_vits16 | L/D/F/DL | 0.829 | 0.670 | 0.521 |
| tempcnn_pixel    | pixel    | dinov3_vits16 | L/D/F    | 0.788 | 0.668 | 0.309 |

## Data

- **Reference labels**: the phenophase of every crown on every date,
  read by eye on the mosaics (PPfoliar codes), at Bouamir and Mbalmayo,
  2022 to 2025: 127 764 labelled crown x dates. L 84 %, F 6 %, D 3 %,
  D-L 3 %; D-F, F-L and the rarer codes are not used.
- **Mosaics**: the aligned orthomosaics of canobsR at 5 cm, 149 dates in
  all.
- **Inputs, per crown and date**: the mean, over the cells of the crown
  entirely in the mosaic (at least 3), of the 384 DINOv3 ViT-S/16
  features and of the colour (gcc = G/(R+G+B), rcc = R/(R+G+B),
  brightness = (R+G+B)/3), raw, without normalisation per mosaic; and
  the number of days since the previous image of the crown.

## The crown model

A **TempCNN**: three temporal convolutions (kernels 3, 3, 1, 64
channels) on the series of each crown, so that the label of a date
depends on the 2 images before and the 2 after; 4 outputs L, D, F, DL.
Then thresholds by stages (D, then F among the non-D, then DL among L
and DL), tuned for the best F1 of each class.

**Validation**: 5 spatial folds (groups of neighbouring crowns): the
model is trained on 4 folds and tested on the 5th, which it has never
seen, 5 times. The F1 of
[`cia_models()`](https://ppierre22.github.io/canobsIA/reference/cia_models.md)
are those of these tests. The model of the package is trained on folds 1
to 4, stopped and thresholded on fold 5 (F1 on fold 5: D 0.831, F 0.670,
DL 0.559, which the package functions reproduce exactly from the same
inputs).

## The pixel model

The same TempCNN on every cell of the DINOv3 grid (0.8 m), with 3
outputs L, D, F, and as inputs the 64 principal axes of the 384 features
(to keep pass 1 small), the colour and the days between images. It was
trained on the points of the labelled crowns, each point taking the
label of its crown (L, D or F). The labels of crowns read on the maps
come from the shares of D, F and L cells of each crown.

## What each choice brings

Tested by the same spatial cross-validation (details in the reports of
the retraining):

- **DINOv3 is indispensable.** The same TempCNN on the colours only (RGB
  and colour indices) reaches about 0.62 for D and 0.31 for DL, against
  0.83 and 0.52.
- **Raw colours**: normalising the colours per mosaic gives the same F1;
  raw colours are kept (simpler, and the same values whatever the extent
  of the mosaic: a river or a cloud does not change them).
- **Window of 2 images before and 2 after**: the best compromise between
  the classes; wider windows bring little, and lose more dates at the
  ends of the series.
- **No date, species, site**: adding the species or the site brings
  little or nothing, and the model stays usable on new sites and
  species.
- **DL as a class**: D-L is as frequent as D; without it, the partly
  leafless crowns are confused with D, and the precision of D falls
  (0.60 instead of 0.79).

## Limits

- Trained on two sites of Central Africa (Bouamir, Mbalmayo) and on
  canobsR mosaics at about 5 cm: on another site, check on a sample of
  labels before trusting the maps.
- The first 2 and the last 2 dates of a series have an incomplete window
  (columns `n_before`, `n_after`).
- F (flush) and above all DL stay much less reliable than D: use the
  probabilities, not only the labels, to aggregate (e.g. the share of
  crowns in flush per date).
