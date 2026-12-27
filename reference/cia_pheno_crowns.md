# Phenophase of tree crowns

Predicts a label for every crown of `crowns` and every date of a series
of orthomosaics: L (leafy), D (leafless), F (flush) or DL (partly
leafless, written "L/D" in the Excel file), with the probability of each
class.

## Usage

``` r
cia_pheno_crowns(
  mosaics,
  crowns,
  out_file,
  model = "tempcnn_couronne",
  id_col = NULL,
  keep_cols = NULL,
  work_dir = NULL,
  layer = NULL,
  device = "auto",
  batch_size = 8,
  weights = NULL,
  weights_dir = NULL,
  pattern = NULL,
  cache_dir = NULL,
  shard = NULL,
  overwrite = FALSE
)
```

## Arguments

- mosaics:

  orthomosaics (.tif files) and/or folders.

- crowns:

  GeoPackage (or shapefile) of the crown polygons.

- out_file:

  output: `.xlsx` (one sheet per site, one row per crown, one column per
  date, as the files of reference labels, plus a sheet of the
  probabilities) or `.csv` (one row per crown and date).

- model:

  see
  [`cia_models()`](https://ppierre22.github.io/canobsIA/reference/cia_models.md).

- id_col:

  column of `crowns` identifying the crowns (default `crown_id`, else
  the row number).

- keep_cols:

  other columns of `crowns` copied to the output (species, ...).

- work_dir:

  folder of the extracted features (default: next to `out_file`).

- layer:

  layer of the GeoPackage, if several.

- device:

  `"auto"`, `"cuda"`, `"cpu"`.

- batch_size:

  tiles sent together to the GPU (lower it if the GPU runs out of
  memory).

- weights, weights_dir:

  local weights of DINOv3 (see
  [`cia_download_weights()`](https://ppierre22.github.io/canobsIA/reference/cia_download_weights.md)).

- pattern:

  optional regular expression that the names of the mosaics must match.

- cache_dir:

  local folder where each mosaic is copied before being read (mosaics on
  a network server).

- shard:

  `"i/n"`: extract only the mosaics i, i + n, i + 2n, ... (first is 0;
  e.g. `"0/2"` and `"1/2"` on two GPUs or cluster nodes); then run again
  without `shard` to predict.

- overwrite:

  logical. Replaces `out_file`.

## Value

The table of the predictions (one row per crown and date), invisibly;
the file is written.

## Details

The model reads each image with the 2 images before and the 2 images
after: the mosaics must be given as a series, at least 5 dates per site,
and their order is the order of the dates in their names (YYYYMMDD, as
made by canobsR, e.g. `20241015_Bouamir_ORTHO_aligned.tif`). A name
without a date, or two mosaics of the same site and date, stop the
function. The site is read in the name too (the part after the date).

The crowns only need their polygons and an identifier: the model uses
neither the species, the site, nor the date. The features of the cells
of the crowns are first extracted from every mosaic with
[`cia_extract()`](https://ppierre22.github.io/canobsIA/reference/cia_extract.md)
(DINOv3, at 5 cm, as for the training): this is the long step, a GPU is
strongly advised. It is kept in `work_dir` and restarts where it
stopped; run it again with more mosaics and only the new ones are
computed.

## Examples

``` r
if (FALSE) { # \dontrun{
p <- cia_pheno_crowns("D:/canobs/Bouamir/ORTHO_aligned", "D:/canobs/crowns_Bouamir.gpkg",
                      "D:/canobs/Bouamir/pheno_couronnes.xlsx", id_col = "tree_id", keep_cols = "species")
} # }
```
