# Compares feature configurations before a large computation

On two overlapping crops of `mosaic`, computes the features with several
configurations (backbone, stride, tile size, resolution) and reports,
for each one: time (extrapolated to the whole mosaic on this computer),
periodic pattern at the stride of the tiles, agreement of the two crops
on the same ground, size of the data. Writes `rapport_configurations.md`
(in French), `results_configurations.json` and PCA images in `out_dir`.

## Usage

``` r
cia_compare(
  mosaic,
  out_dir,
  configs = NULL,
  weights = NULL,
  size = 5000,
  device = "auto",
  precision = "auto"
)
```

## Arguments

- mosaic:

  path of an orthomosaic.

- out_dir:

  output folder.

- configs:

  list of configurations, each a list with `backbone` and optionally
  `stride`, `tile_size`, `resolution`; NULL for the default comparison
  (DINOv2 ViT-S/14 at strides 126, 98 and 70; DINOv2 with registers;
  DINOv2 ViT-B/14; DINOv3 ViT-S/16; DINOv3 ViT-L/16 satellite).

- weights:

  named list `list(backbone = file)` for backbones without public
  weights (PlantNet).

- size:

  side of the crops, in pixels.

- device, precision:

  see
  [`cia_features()`](https://ppierre22.github.io/canobsIA/reference/cia_features.md).

## Value

The path of the report (invisibly).

## Examples

``` r
if (FALSE) { # \dontrun{
cia_compare("C:/R_projects/canobsIA_data/20260105_Bouamir_ORTHO_aligned_local.tif",
            "C:/R_projects/canobsIA_data/configurations")
} # }
```
