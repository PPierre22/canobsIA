# List the orthomosaics of one or several folders

Reads only the headers of the files (fast, also on a network server such
as WORK): nothing is copied. Use the result to choose the mosaics to
process (dates, sites), then give the column `path` (or a subset of it)
to
[`cia_extract()`](https://ppierre22.github.io/canobsIA/reference/cia_extract.md).

## Usage

``` r
cia_list_mosaics(paths, pattern = NULL, from = NULL, to = NULL)
```

## Arguments

- paths:

  folders and/or files (.tif). Files whose name contains "mask" are
  ignored.

- pattern:

  optional regular expression that the names must match (e.g.
  `"ORTHO_aligned"`).

- from, to:

  optional first / last date (Date or "YYYY-MM-DD"), inclusive.

## Value

A data.frame, one row per mosaic sorted by date: path, name, date,
width, height, bands, res_m, crs, xmin, ymax, nodata, gb (size in GB),
grid_dx, grid_dy (position of the origin in the pixel grid: identical
for all the dates of a site when its mosaics share one pixel grid),
error.

## Examples

``` r
if (FALSE) { # \dontrun{
m <- cia_list_mosaics("//server/WORK/canobs/Bouamir/ORTHO_aligned", from = "2024-01-01")
table(format(m$date, "%Y"))
} # }
```
