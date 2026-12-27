# Crop of a small area of an orthomosaic, for tests

Writes a square crop of an orthomosaic (same bands, type, CRS,
resolution and nodata), to try the analyses quickly on a small area
before running them on whole mosaics (a canobs mosaic is often 50 000 px
wide or more). The name of the crop keeps the date of the mosaic at its
start, so that
[`cia_features()`](https://ppierre22.github.io/canobsIA/reference/cia_features.md)
reads it.

## Usage

``` r
cia_crop_mosaic(
  mosaic,
  out_file = NULL,
  size = 5000,
  x = NULL,
  y = NULL,
  overwrite = FALSE
)
```

## Arguments

- mosaic:

  path of the orthomosaic (.tif).

- out_file:

  path of the crop; by default `<mosaic>_crop<size>.tif`, next to the
  mosaic.

- size:

  side of the crop, in pixels (5000 px = 250 m at 5 cm).

- x, y:

  centre of the crop, in the coordinates (CRS) of the mosaic; by default
  the centre of the mosaic.

- overwrite:

  logical. Replaces an existing crop.

## Value

A list: `output` (path of the crop), `width`, `height`, `col_off`,
`row_off` (position in the mosaic, pixels) and `valid_fraction` (part of
the crop inside the mosaic, i.e. not nodata).

## Examples

``` r
if (FALSE) { # \dontrun{
crop <- cia_crop_mosaic("C:/R_projects/canobsIA_data/20260105_Bouamir_ORTHO_aligned_local.tif")
cia_features(crop$output, "C:/R_projects/canobsIA_data/features")
} # }
```
