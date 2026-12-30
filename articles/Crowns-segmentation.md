# Segmentation of tree crowns

From the RGB orthomosaics of a site to one GeoPackage of tree crowns,
without digitizing anything:

| Function | What it does | Needs |
|----|----|----|
| [`cia_canopyrs_setup()`](https://ppierre22.github.io/canobsIA/reference/cia_canopyrs_setup.md) | installs the segmentation model, once per computer | 4 GB of disk |
| [`cia_crowns_segmentation()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_segmentation.md) | draws the visible crowns of each mosaic: one GeoPackage per date | an NVIDIA GPU, 6.5 GB of free memory |
| [`cia_crowns_vote()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_vote.md) | keeps the crowns found again at several dates: one GeoPackage per site | nothing special |

![Top: orthomosaic of a part of Mbalmayo (Cameroon), 13 February 2025,
269 m x 78 m. Bottom: the 310 crowns kept by the vote between 12 dates,
from December 2024 to May 2025](crowns_segmentation.jpg)

Top: orthomosaic of a part of Mbalmayo (Cameroon), 13 February 2025, 269
m x 78 m. Bottom: the 310 crowns kept by the vote between 12 dates, from
December 2024 to May 2025

One date is enough to draw crowns. But the model does not make the same
errors at every date: a crown can be missed in the shade, cut in two, or
merged with its neighbour. With a series of flights over the same
canopy, the crowns that come back from one date to the next are kept,
and the others are left out.

## Installation, once

``` r

library(canobsIA)
cia_setup()                          # Python environment of canobsIA, if it is not installed yet
cia_canopyrs_setup("D:/canopyrs")    # code and weights of CanopyRS, in a folder of their own
```

## The mosaics

- RGB GeoTIFFs in a projected CRS (metres), with the date first in the
  name, as canobsR writes them:
  `20250213_Mbalmayo_ORTHO_aligned_local.tif`. The vote reads the date
  (`YYYYMMDD`) in the name.
- For the vote: one site at a time, **aligned** mosaics that cover the
  same area.
- The function has been tested on areas of 2 to 6 ha, not yet on the
  whole mosaic of an observatory (100 ha or more). Start with an area of
  interest, cut with a margin of about 40 m so that the crowns of its
  edges are seen whole:

``` r

m    <- cia_list_mosaics("D:/Mbalmayo/ORTHO_aligned", from = "2024-12-01", to = "2025-05-15")
zone <- terra::vect("D:/Mbalmayo/zone.gpkg")                         # one polygon, same CRS as the mosaics
out  <- "D:/Mbalmayo/canobs_results/segmentation"                    # folder of the results

crop_mosaic <- function(path, folder, margin = 45) {
   f <- file.path(folder, basename(path))                            # the name, and so the date, is kept
   if (!file.exists(f))
      terra::crop(terra::rast(path)[[1:3]], terra::ext(zone) + margin, filename = f, datatype = "INT1U")
   f
}
dir.create(file.path(out, "mosaics"), recursive = TRUE)
mosaics <- vapply(m$path, crop_mosaic, "", folder = file.path(out, "mosaics"), USE.NAMES = FALSE)
```

`mosaics` is what the next functions need: the paths of the `.tif`
files, one per date. For crops that are already in a folder,
`mosaics <- cia_list_mosaics("D:/Mbalmayo/ORTHO_area")$path` is enough.

## Case 1: a new site

**One mosaic only.** The segmentation gives directly the GeoPackage of
this date:

``` r

s <- cia_crowns_segmentation(mosaics[1], file.path(out, "crowns"))
terra::plotRGB(terra::rast(mosaics[1]))
terra::plot(terra::vect(s$output), border = "white", add = TRUE)
```

**A list of mosaics.** The same function takes all the dates, then the
vote makes one GeoPackage out of them:

``` r

# 1. one GeoPackage of crowns per date (about 3 minutes per date for 6 ha on a laptop GPU)
s <- cia_crowns_segmentation(mosaics, file.path(out, "crowns"))
s[, c("mosaic", "status", "crowns", "minutes")]

# 2. the crowns seen on at least one third of the dates (about 1 minute for 12 dates)
v <- cia_crowns_vote(s, file.path(out, "Mbalmayo_crowns_20250512.gpkg"))
v$crowns       # number of crowns kept
v$min_dates    # number of dates asked for
```

The image at the top of this page was made with these two calls and
their default settings, on 12 dates. Files:

    canobs_results/segmentation/
      mosaics/                                             the crops, one per date
      crowns/
        20241212_Mbalmayo_ORTHO_aligned_local_crowns.gpkg  crowns of one date: keep these files
        20241227_Mbalmayo_ORTHO_aligned_local_crowns.gpkg
        ...
      Mbalmayo_crowns_20250512.gpkg                        result of the vote

An interrupted run is simply started again: the dates already done are
not computed again. A message `Error in sys.excepthook` at the very end,
after the last `ok`, is harmless: the files are complete.

## Case 2: a new date on a site already processed

Two weeks later, a new mosaic arrives. Keep the same folder of crowns
and the same settings: only the new date goes through the model, then
the vote is made again with all the dates, the earlier ones being read
from their files.

``` r

new <- crop_mosaic("D:/Mbalmayo/ORTHO_aligned/20250527_Mbalmayo_ORTHO_aligned_local.tif", file.path(out, "mosaics"))

# 1. the new date only
cia_crowns_segmentation(new, file.path(out, "crowns"))

# 2. the vote, with all the dates of the folder: the crowns as known at the last date
v <- cia_crowns_vote(file.path(out, "crowns"), file.path(out, "Mbalmayo_crowns_20250527.gpkg"))
v$dates        # the dates used, the new one last
v$seen_last    # number of crowns seen at the new date
```

The mosaics of the earlier dates are no longer needed, only their
`*_crowns.gpkg`. Giving the whole list of mosaics to
[`cia_crowns_segmentation()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_segmentation.md)
also works: those already done come back with the status `already done`.

Two things to know when a series grows:

- **Fallen trees.** A crown that was seen many times keeps its votes
  after the tree fell. The column `last_seen` gives the last date where
  it was found; look at the large crowns that have not been seen for
  several dates:

``` r

k   <- terra::vect(v$output)
old <- k[as.Date(k$last_seen) < max(v$dates) - 60 & k$area_m2 > 100, ]
```

- **Long series.** `n_last = 12` votes with the 12 most recent dates
  only, so that the oldest state of the canopy is forgotten little by
  little.

`crown_id` is the rank of the crown in one file. It is not a permanent
identifier: it changes at each vote.

## What the GeoPackages contain

| File | Columns |
|----|----|
| one date (`*_crowns.gpkg`) | `crown_id`, `score_detector`, `score_segmenter`, `score` (geometric mean of both), `area_m2` |
| vote | `crown_id`, `n_dates` and `share` (number and share of the dates that saw the crown), `score` (mean), `first_seen`, `last_seen`, `seen_last` (1 if seen at the last date), `dates`, `area_m2` |

These crowns can be given to
[`cia_pheno_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns.md)
(`id_col = "crown_id"`) to get the phenophase of each crown and date
([tutorial](https://ppierre22.github.io/canobsIA/articles/Phenophases.md)).

## Settings

| To get | Change |
|----|----|
| more crowns, also the doubtful ones | `score` of [`cia_crowns_segmentation()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_segmentation.md) lower (0.2), `min_dates` of [`cia_crowns_vote()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_vote.md) lower |
| fewer but surer crowns | `min_dates` higher: more than half of the dates is a strict majority |

`score` must be the same for all the dates of a vote; in case of change,
use another folder or `overwrite = TRUE`. `min_dates` can be tried at
will: the vote does not run the model again.

How the vote works: two outlines of different dates are the same crown
if they share at least half of their total area (`min_iou = 0.5`), and
each date has one vote per crown. The outline kept is the area covered
by at least half of the dates that saw the crown. Where two crowns
overlap, the one with more votes and better scores is kept whole.

## Limits

- The crowns are predictions: check them before using them as
  references.
- The large crowns of the canopy are well drawn, also those of leafless
  trees. The understorey and the dark areas are incomplete, and
  neighbouring crowns that look alike can be merged.
- The gain of the vote over one good date is moderate, and it does not
  correct an error that the model repeats at every date.

## Credits

The segmentation is the work of the authors of
[CanopyRS](https://github.com/hugobaudchon/CanopyRS) (Hugo Baudchon and
co-authors): a DINO detector trained on tropical forests, then SAM 2
(Meta). CanopyRS is made for Linux; canobsIA ported it to Windows,
without changing its code or its weights, and added the vote between
dates. If you use these functions, please cite their paper: Baudchon H.
et al. (2026). [SelvaBox: A high-resolution dataset for tropical tree
crown detection](https://openreview.net/forum?id=GH7z1RURL6). ICLR 2026.
