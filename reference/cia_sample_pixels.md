# Fixed sample of pixels in each crown

Draws once, inside each crown eroded by `min_dist_edge`, up to
`n_per_crown` points on a regular grid of step `spacing` (anchored on
the origin of the CRS), and writes them to a GeoPackage of points. These
points are then given to
[`cia_extract()`](https://ppierre22.github.io/canobsIA/reference/cia_extract.md):
at every date, each point takes the features of the cell that contains
it, so that each point has a time series (the same pixels at every date,
not a new random draw). The draw depends only on `seed` and on the
identifier of the crown: a crown keeps its points if the selection of
crowns changes.

## Usage

``` r
cia_sample_pixels(
  crowns,
  out_file,
  id_col,
  ids = NULL,
  spacing = 1,
  min_dist_edge = 2,
  n_per_crown = 20,
  min_points = 5,
  seed = 1,
  keep_cols = NULL,
  overwrite = FALSE
)
```

## Arguments

- crowns:

  path of the crowns (polygons, projected CRS in metres).

- out_file:

  GeoPackage of points to write (layer "points"). Open it in QGIS to
  check.

- id_col:

  column identifying the crowns (unique values).

- ids:

  optional identifiers of the crowns to use (e.g.
  `cia_stratify(...)[[id_col]]`); default all.

- spacing:

  step of the grid of points, in m. Keep it \>= the size of the cells of
  the feature maps (0.7 m for DINOv2, 0.8 m for DINOv3 at 5 cm) so that
  two points never fall in the same cell.

- min_dist_edge:

  inner buffer, in m (2 in the article): points at least this far from
  the edge of the crown.

- n_per_crown:

  maximum number of points per crown (all the points of the grid if 0).

- min_points:

  crowns with fewer points (small crowns) are left out.

- seed:

  seed of the draw.

- keep_cols:

  columns of the crowns copied to the points (default: all).

- overwrite:

  logical. The points of a run should not change once the extraction has
  started.

## Value

A list: output, crowns_in_file, crowns_asked, crowns_kept,
crowns_too_small, points, and the parameters.
