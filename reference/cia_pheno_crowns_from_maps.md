# Phenophase of tree crowns from the maps

Labels every crown on every map of
[`cia_pheno_maps()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_maps.md):
each cell whose centre is inside the crown gets a label (L, D or F) by
the thresholds of the pixel model, then the crown gets its label from
the shares of D, F and L cells, by a rule tuned on the reference labels,
which also gives the class DL (partly leafless): F if enough F cells;
else DL if enough D and enough L cells; else D if enough D cells; else
L.

## Usage

``` r
cia_pheno_crowns_from_maps(
  maps,
  crowns,
  out_file,
  model = "tempcnn_pixel",
  id_col = NULL,
  keep_cols = NULL,
  layer = NULL,
  overwrite = FALSE
)
```

## Arguments

- maps:

  maps (`*_pheno.tif`) and/or folders of maps.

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

- layer:

  layer of the GeoPackage, if several.

- overwrite:

  logical. Replaces `out_file`.

## Value

The table of the predictions (one row per crown and date), invisibly;
the file is written.

## Details

The labels are consistent with the maps and the crowns can be drawn
after the maps were made, but they are a little less reliable than those
of
[`cia_pheno_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns.md),
which reads the whole crown (cross-validation: same F1 for the flush,
about 0.04 less for D and 0.2 less for DL).
