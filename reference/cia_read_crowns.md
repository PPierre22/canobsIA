# Reads the features of crowns written by cia_extract()

Needs the R package arrow. Features stored in int16 are converted to
their values (x scale of the metadata).

## Usage

``` r
cia_read_crowns(path, min_dist_edge = 0, dates = NULL)
```

## Arguments

- path:

  a Parquet file, or the folder of a backbone (`<out_dir>/<backbone>`)
  or its subfolder `crowns`.

- min_dist_edge:

  keep the cells at least this far (m) from the edge of their crown (2
  in the article); 0 keeps all. Points (NaN) are always kept.

- dates:

  optional vector of dates (Date or "YYYY-MM-DD") to read.

## Value

A data.frame (one row per cell, crown and date), with the parameters of
the run in attribute "canobsia".
