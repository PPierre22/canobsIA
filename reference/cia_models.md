# Phenophase models stored in the package

The trained models that
[`cia_pheno_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns.md),
[`cia_pheno_maps()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_maps.md)
and
[`cia_pheno_crowns_from_maps()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns_from_maps.md)
apply.

## Usage

``` r
cia_models()
```

## Value

A data.frame: model, scale ("couronne" or "pixel"), backbone, classes,
F1_D, F1_F, F1_DL (spatial cross-validation on the reference labels),
version.

## Details

- `"tempcnn_couronne"`: one label per crown and date (L leafy, D
  leafless, F flush, DL partly leafless). For every image of a crown, a
  TempCNN reads the mean DINOv3 features and the mean colour (gcc, rcc,
  brightness) of the crown on that image, on the 2 images before and on
  the 2 images after (about +-1 month), and the number of days since the
  previous image. The date, the species, the site and the temperament
  are not inputs.

- `"tempcnn_pixel"`: the same window for every cell of the DINOv3 grid
  (16 x 16 pixels of the mosaic, 0.8 m at 5 cm); probabilities of L, D
  and F. Used for the maps.

## Examples

``` r
if (FALSE) { # \dontrun{
cia_models()
} # }
```
