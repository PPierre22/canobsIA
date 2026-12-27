# State of the extraction runs of a folder

State of the extraction runs of a folder

## Usage

``` r
cia_extract_status(out_dir)
```

## Arguments

- out_dir:

  the `out_dir` of
  [`cia_extract()`](https://ppierre22.github.io/canobsIA/reference/cia_extract.md).

## Value

A data.frame, one row per backbone and mosaic: status, seconds,
n_crowns, n_cells, parquet_mb, error, host, finished.
