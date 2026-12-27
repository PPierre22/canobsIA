# Features of fixed pixels of tree crowns over series of orthomosaics (training data)

For every orthomosaic of `mosaics`, computes the feature map of every
backbone of `backbones` (as
[`cia_features()`](https://ppierre22.github.io/canobsIA/reference/cia_features.md),
mode v2) and writes the features of the cells that contain the points of
`crowns` (usually the fixed pixels drawn by
[`cia_sample_pixels()`](https://ppierre22.github.io/canobsIA/reference/cia_sample_pixels.md))
to a Parquet file per mosaic and backbone: one row per point and date,
with
`<id_col>, <keep_cols>, date, mosaic, row, col, x, y, dist_edge, R, G, B, valid_frac, f000, f001, ...`.
The feature maps themselves are not written (unless
`keep_features = TRUE`).

## Usage

``` r
cia_extract(
  mosaics,
  crowns,
  out_dir,
  backbones = "dinov2_vits14",
  id_col = NULL,
  keep_cols = NULL,
  layer = NULL,
  cache_dir = NULL,
  weights = NULL,
  weights_dir = NULL,
  stride = NULL,
  tile_size = NULL,
  resolution = NULL,
  precision = c("auto", "fp32", "fp16", "bf16"),
  dtype = c("int16", "float32"),
  batch_size = 8,
  device = "auto",
  keep_features = FALSE,
  pattern = NULL,
  shard = NULL,
  overwrite = FALSE,
  min_dist_edge = 0,
  extra = NULL
)
```

## Arguments

- mosaics:

  orthomosaics (.tif files) and/or folders of orthomosaics (date read in
  the names, YYYYMMDD).

- crowns:

  GeoPackage (or shapefile) of crown polygons, or of points; any CRS
  (reprojected).

- out_dir:

  output folder (one subfolder per backbone).

- backbones:

  one or several backbones, see
  [`cia_backbones()`](https://ppierre22.github.io/canobsIA/reference/cia_backbones.md).

- id_col:

  column of `crowns` identifying the points or crowns (unique values),
  e.g. `"point_id"` for the points of
  [`cia_sample_pixels()`](https://ppierre22.github.io/canobsIA/reference/cia_sample_pixels.md);
  default `crown_id` if present, else the row number.

- keep_cols:

  other columns of `crowns` copied to the output (e.g.
  `c("crown_id", "species")` for the points of
  [`cia_sample_pixels()`](https://ppierre22.github.io/canobsIA/reference/cia_sample_pixels.md)).

- layer:

  layer of the GeoPackage (default: the first one).

- cache_dir:

  local folder where each mosaic is copied before being read, then
  deleted (mosaics on a network server such as WORK: one copy per mosaic
  for all the backbones, instead of reading through the network); NULL
  reads the mosaics where they are.

- weights:

  NULL, a file (one backbone) or a named list `list(backbone = file)`.

- weights_dir:

  folder of weights saved by
  [`cia_download_weights()`](https://ppierre22.github.io/canobsIA/reference/cia_download_weights.md).

- stride, tile_size, resolution, precision, dtype, batch_size, device:

  see
  [`cia_features()`](https://ppierre22.github.io/canobsIA/reference/cia_features.md).

- keep_features:

  logical. Also writes the feature maps (GeoTIFF) in
  `<out_dir>/<backbone>/features`.

- pattern:

  optional regular expression that the names of the mosaics must match.

- shard:

  `"i/n"`: this call only takes the mosaics i, i + n, i + 2n, ... (first
  is 0), for parallel jobs.

- overwrite:

  logical. Recomputes the mosaics already done.

- extra:

  other sets of points read from the same feature maps (no second
  computation), each written in its own folder with the same layout: a
  list of lists
  `list(crowns = file, out_dir = dir, id_col = ..., keep_cols = c(...), dates = c("2023-01-05", ...))`.
  `dates` (optional) limits the set to the mosaics of these dates. A
  mosaic already done for `crowns` but not for an extra set is computed
  again for that set only.

- min_dist_edge:

  only the cells at least this far (m) from the edge of their crown are
  written: less data, but the inner buffer can no longer be made smaller
  afterwards. Default 0: every cell (the buffer is then chosen in
  [`cia_read_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_read_crowns.md)).

## Value

A data.frame: backbone, mosaic, date, status ("done", "exists",
"error"), seconds, n_crowns (number of distinct `id_col` written: points
or crowns), n_cells (rows written), parquet_mb, output, error.

## Details

- `R, G, B`: mean colour of the pixels of the cell, `valid_frac`: part
  of its pixels with data. They are there to filter shadows, gaps and
  the edges of the mosaics afterwards.

- `crowns` can also be polygons: every cell whose centre lies inside is
  written, with `dist_edge` (distance to the edge of the polygon).

- Each mosaic is read once for all the backbones; with `cache_dir` it is
  first copied to a local disk.

- Restart: run the same call again after an interruption (crash, end of
  a SLURM job): the mosaics already done are skipped. The parameters of
  the run are saved in `<out_dir>/<backbone>/run.json` and checked at
  every restart: a call with other parameters (stride, precision,
  weights, crowns, ...) is refused, so that a run never mixes
  incomparable data.

- Traceability: `run.json`, `status/<mosaic>.json` (times, counts,
  machine, versions, metadata CANOBS\_\* of the mosaic) and `log.txt`;
  the parameters are also in the metadata of every Parquet file.

- Several machines or SLURM jobs can share `out_dir` with
  `shard = "i/n"` (the same can be run without R:
  `python -m canobsia extract ...`).

## Examples

``` r
if (FALSE) { # \dontrun{
res <- cia_extract(c("D:/canobs/Mbalmayo/ORTHO_aligned", "D:/canobs/Bouamir/ORTHO_aligned"),
                   crowns = "D:/canobs/crowns_Mbalmayo_Bouamir.gpkg", id_col = "tree_id",
                   out_dir = "D:/canobsIA/training", backbones = c("dinov2_vits14", "dinov3_vits16"))
d <- cia_read_crowns("D:/canobsIA/training/dinov2_vits14", min_dist_edge = 2)
} # }
```
