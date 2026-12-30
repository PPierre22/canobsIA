# Crowns found again at several dates (vote between dates)

From the crowns drawn by
[`cia_crowns_segmentation()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_segmentation.md)
on each mosaic of a site, makes one GeoPackage with the crowns that are
seen at several dates, each with the outline shared by most of these
dates. The errors of one date (shadows, blur, tree without leaves) are
not repeated at the others, so they are voted out. About one minute for
12 dates of 750 crowns, without GPU: when a date is added, run it again
on all the files, only the new mosaic needs the segmentation.

## Usage

``` r
cia_crowns_vote(crowns, output, min_dates = NULL, min_iou = 0.5, n_last = NULL)
```

## Arguments

- crowns:

  the outputs of
  [`cia_crowns_segmentation()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_segmentation.md)
  for **one** site: its data.frame, or the paths of the GeoPackages, or
  the folder that holds them (files `*_crowns.gpkg`). One file per date,
  with the date (`YYYYMMDD`) in its name, all made with the same
  `score`.

- output:

  GeoPackage to write (replaced if it exists).

- min_dates:

  minimum number of dates where a crown is seen. Default: one third of
  the dates, at least 2. Higher: fewer crowns, but surer ones; more than
  half of the dates is a strict majority.

- min_iou:

  minimum IoU between two outlines of the same crown, between 0 and 1.

- n_last:

  optional: uses only the `n_last` most recent dates.

## Value

A list (invisibly): `output`, `crowns` (number of crowns), `dates` used,
`min_dates`, `seen_last` (number of crowns seen at the last date). The
GeoPackage has one polygon per crown: `crown_id`, `n_dates` and `share`
(number and share of the dates that saw it), `score` (mean),
`first_seen`, `last_seen`, `seen_last` (1 if seen at the last date),
`dates`, `area_m2`. `crown_id` is the rank in this file: it changes from
one vote to another.

## Details

How the vote works:

1.  two outlines of different dates are the same crown if their IoU
    (shared area / total area) is at least `min_iou`; each date gives at
    most one vote to a crown;

2.  the crowns seen on at least `min_dates` dates are kept;

3.  the outline of a crown is the area covered by at least half of the
    dates that saw it (majority);

4.  where two crowns overlap, the one with more votes and better scores
    is kept whole; the other one loses the shared part, or is removed if
    this part is more than 30 % of it.

The mosaics must be aligned with each other (aligned mosaics of canobsR)
and cover the same area: a crown outside some of the mosaics has fewer
chances to be seen. A tree that fell keeps the votes of the earlier
dates: the columns `last_seen` and `seen_last` show the crowns to check,
and `n_last` limits the vote to the recent dates.

## See also

[`cia_crowns_segmentation()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_segmentation.md)

## Examples

``` r
if (FALSE) { # \dontrun{
out <- "D:/Mbalmayo/canobs_results/segmentation"
mosaics <- cia_list_mosaics("D:/Mbalmayo/ORTHO_area")$path      # the same area at each date
s <- cia_crowns_segmentation(mosaics, file.path(out, "crowns"))
v <- cia_crowns_vote(s, file.path(out, "Mbalmayo_crowns_vote.gpkg"))
} # }
```
