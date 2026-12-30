# Maps of phenophase probabilities

Writes, for every mosaic of a series, a GeoTIFF of 3 bands: the
probabilities of L (leafy), D (leafless) and F (flush), x 254 in uint8
(255 = nodata), named `<mosaic>_pheno.tif`. The whole mosaic is covered:
the features are computed on overlapping tiles blended with Gaussian
weights, so there is no gap and no seam between tiles.

## Usage

``` r
cia_pheno_maps(
  mosaics,
  out_dir,
  model = "tempcnn_pixel",
  fine = FALSE,
  step = c("all", "cells", "maps"),
  work_dir = NULL,
  device = "auto",
  batch_size = 8,
  block = 128,
  keep_work = FALSE,
  dtype = c("uint8", "float32"),
  shard = NULL,
  weights = NULL,
  weights_dir = NULL,
  pattern = NULL,
  mask = NULL,
  mask_value = NULL,
  overwrite = FALSE
)
```

## Arguments

- mosaics:

  orthomosaics (.tif files) and/or folders.

- out_dir:

  output folder.

- model:

  a pixel model, see
  [`cia_models()`](https://ppierre22.github.io/canobsIA/reference/cia_models.md).

- fine:

  logical. Grid of half a cell (see above).

- step:

  `"all"`, `"cells"` or `"maps"`.

- work_dir:

  folder of the files of pass 1 (default `<out_dir>/_work`).

- device:

  `"auto"`, `"cuda"`, `"cpu"`.

- batch_size:

  tiles sent together to the GPU (lower it if the GPU runs out of
  memory).

- block:

  cells per side of the blocks of pass 2 (memory: about block^2 x dates
  x 270 bytes).

- keep_work:

  logical. Keeps the files of pass 1.

- dtype:

  `"uint8"` (probability x 254, 255 = nodata) or `"float32"`.

- shard:

  `"i/n"` (first is 0: `"0/2"`, `"1/2"`): pass 1 takes the mosaics i,
  i + n, ..., pass 2 the sites i, i + n, ...

- weights, weights_dir:

  local weights of DINOv3 (see
  [`cia_download_weights()`](https://ppierre22.github.io/canobsIA/reference/cia_download_weights.md)).

- pattern:

  optional regular expression that the names of the mosaics must match.

- mask:

  optional raster of the areas to leave out of the maps (river, rock,
  any non-forest area), of any grid, resolution or CRS: as in
  [`terra::mask()`](https://rspatial.github.io/terra/reference/mask.html),
  a cell of the maps is set to nodata where the mask, at the centre of
  the cell, equals one of `mask_value`, or is NA when `mask_value` is
  NULL. Masked cells are not computed. Used in pass 2: it can be changed
  and pass 2 run again alone (`step = "maps"`, `keep_work = TRUE` at the
  first run).

- mask_value:

  value(s) of `mask` to leave out (e.g. `1`), or NULL to leave out the
  NA cells of the mask.

- overwrite:

  logical. Replaces `out_file`.

## Value

A list: pass1 and pass2 (data.frames of what was done), seconds,
out_dir.

## Details

Resolution: one value per cell of the DINOv3 grid, i.e. 16 x 16 pixels
of the mosaic (0.8 m at 5 cm), the resolution of the information of the
model. `fine = TRUE` gives a grid of half a cell (0.4 m) by computing
the features on 4 grids moved by half a cell: 4 times the computation
time of the first pass, and maps 4 times larger. The value of a fine
cell still describes the 16 x 16 pixels around it.

As for
[`cia_pheno_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns.md),
the series needs at least 5 dates per site, ordered by the dates of the
names, and the mosaics of a site must share one pixel grid
(ORTHO_aligned of canobsR).

Two passes, each can be split over several GPUs or cluster nodes with
`shard = "i/n"` and run alone with `step`:

1.  `step = "cells"`: every mosaic alone (GPU): DINOv3, then the inputs
    of the model for every cell, kept in `work_dir` (about 6 times
    smaller than the 384 features).

2.  `step = "maps"`: the site by blocks of `block` x `block` cells: the
    series of every cell through the TempCNN, the probabilities of every
    date. The files of pass 1 are deleted at the end unless
    `keep_work = TRUE`.

## Examples

``` r
if (FALSE) { # \dontrun{
m <- cia_pheno_maps("D:/canobs/Bouamir/ORTHO_aligned", "D:/canobs/Bouamir/canobs_results/phenology/maps")
# leave the river out (cells of value 1 of the mask)
m <- cia_pheno_maps("D:/canobs/Mbalmayo/ORTHO_aligned", "D:/canobs/Mbalmayo/canobs_results/phenology/maps",
                    mask = "D:/canobs/Mbalmayo/masque_fleuve.tif", mask_value = 1)
terra::plot(terra::rast(m$pass2$output[1]))
} # }
```
