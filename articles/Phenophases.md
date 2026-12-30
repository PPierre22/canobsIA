# Phenophases of crowns and maps of phenophases

Three functions, which share the same model inputs and the same series
of mosaics:

| Function | Gives | When |
|----|----|----|
| [`cia_pheno_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns.md) | a label per crown and date: L, D, F or DL, with the probabilities | you have the crowns: the most reliable |
| [`cia_pheno_maps()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_maps.md) | one map per date: probabilities of L, D and F at 0.8 m (0.4 m with `fine = TRUE`) | to see the whole canopy, crowns not drawn yet |
| [`cia_pheno_crowns_from_maps()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns_from_maps.md) | a label per crown and date, read on the maps | crowns drawn after the maps |

L: leafy; D: leafless; F: flush (new, light leaves); DL: partly leafless
(the reference labels `D-L` / `L-D` of PPfoliar, `L/D` in the Excel
files).

## The series of mosaics

The model reads each image with the **2 images before and the 2 images
after** (about +-1 month at one flight every two weeks), and the number
of days between them. So:

- the mosaics are given as a **series**, at least **5 dates per site**;
  the functions stop otherwise;
- the date and the site are read in the **name** of the mosaic, as
  canobsR writes it: `20241212_Mbalmayo_ORTHO_aligned_local.tif` (date
  `YYYYMMDD` first, then the site); a name without a date, or two
  mosaics of the same site and date, stop the function;
- the order is the order of the dates, whatever the order of the files
  given;
- the first 2 and the last 2 dates of a series have an incomplete window
  (fewer images on one side): their labels are less reliable. The output
  says it (`n_before`, `n_after`). To study December to May, give from
  mid-November to mid-June.
- the mosaics of a site must share one pixel grid (the **aligned**
  mosaics of canobsR) for the maps.

``` r

library(canobsIA)
m <- cia_list_mosaics("D:/IA_train/RGB_mosaics/mbalmayo", from = "2024-11-01", to = "2025-06-30")
m[, c("name", "date", "res_m", "width", "height")]
```

The model uses neither the date, the species, the site, nor the
temperament: only the images.

## Labels of crowns

``` r

p <- cia_pheno_crowns(m$path, "D:/IA_train/couronnes_Mbalmayo.gpkg", "D:/Mbalmayo/canobs_results/phenology/pheno_Mbalmayo.xlsx",
                      id_col = "id", keep_cols = "tx_sp_lvl")
```

- `crowns`: a GeoPackage (or shapefile) of polygons, in any CRS. Only
  the polygons and the identifier are used; `keep_cols` copies other
  columns (species…) to the output.
- For every mosaic, the DINOv3 features of the cells (16 x 16 pixels,
  0.8 m at 5 cm) of every crown are extracted
  ([`cia_extract()`](https://ppierre22.github.io/canobsIA/reference/cia_extract.md),
  with the settings of the training: 5 cm, tiles of 512 px every 128 px,
  fp16 on GPU). This is the long step. It is kept in `work_dir`
  (default: `<output>_features`): run again with new mosaics, only these
  are computed. A crown needs at least 3 cells entirely inside a mosaic.
- Then the mean features and colour of each crown on each date go
  through the TempCNN.

The **Excel** output (`.xlsx`, needs the package writexl) is laid out
like the files of reference labels:

| site     | id  | tx_sp_lvl          | n   | 2024_11_12 | 2024_11_27 | 2024_12_12 | …   |
|----------|-----|--------------------|-----|------------|------------|------------|-----|
| Mbalmayo | 5   | Lophira alata      | 16  | L;         | L;         | D;         | …   |
| Mbalmayo | 12  | Terminalia superba | 16  | L;         | L/D;       | D;         | …   |

one sheet per site, then a sheet `probabilites` (one row per crown x
date: `P_L, P_D, P_F, P_DL`, `label`, `n_before`, `n_after`, `n_cells`)
and a sheet `lisez-moi`. With a `.csv` output, the table of the sheet
`probabilites` only. The function also returns this table.

How a label is decided from the probabilities: D if P(D) \> its
threshold; else F if P(F) / (1 - P(D)) \> its threshold; else DL if
P(DL) / (P(L) + P(DL)) \> its threshold; else L. The thresholds were
tuned for the best F1 of each class on the reference labels
([`cia_models()`](https://ppierre22.github.io/canobsIA/reference/cia_models.md)
and the `.json` file of the model).

## Maps

``` r

mp <- cia_pheno_maps(m$path, "D:/Mbalmayo/canobs_results/phenology/maps_Mbalmayo")
terra::plot(terra::rast(mp$pass2$output[3]))
```

One GeoTIFF per date, `<mosaic>_pheno.tif`: 3 bands `P_L`, `P_D`, `P_F`,
probability x 254 in uint8 (255 = nodata), tiled, compressed, with
overviews, on a grid common to all the dates of the site. In QGIS: bands
1, 2, 3 as red, green, blue shows leafy in red, leafless in green, flush
in blue; or one band in pseudo-colours from 0 to 254. The maps have no
band DL: “partly leafless” is a state of a crown, a mix of leafy and
leafless cells, read by
[`cia_pheno_crowns_from_maps()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns_from_maps.md).

**The whole mosaic is covered**: the features are computed on
overlapping tiles (512 px every 128 px) blended with Gaussian weights,
so there is no gap and no seam between tiles. The resolution, 0.8 m, is
that of the model (a DINOv3 token is a patch of 16 x 16 pixels).

**Finer grid**: `fine = TRUE` computes the features on 4 grids moved by
half a cell and interleaves them, for maps at 0.4 m. 4 times the time of
the first pass and maps 4 times larger; the value of a fine cell still
describes the 16 x 16 pixels around it (a smoother map, not more
information). A warning says so.

### Masks of non-forest areas

A river, a rock, a road: areas where the phenophases mean nothing. As
with
[`terra::mask()`](https://rspatial.github.io/terra/reference/mask.html):

``` r

mp <- cia_pheno_maps(m$path, "D:/Mbalmayo/canobs_results/phenology/maps_Mbalmayo",
                     mask = "D:/masks/river_Mbalmayo.tif", mask_value = 1)
```

A cell of the maps is set to nodata where the mask, at the centre of the
cell, equals one of `mask_value` (`mask_value = NULL`: where the mask is
NA). The mask can have any grid, resolution and CRS; outside its extent,
nothing is masked; a mask that does not overlap the maps (another site)
is refused. Masked cells are not computed. The mask is used in the
second pass only, so it can be changed later without computing DINOv3
again:

``` r

mp <- cia_pheno_maps(m$path, out, keep_work = TRUE)                     # first run: keep pass 1
mp <- cia_pheno_maps(m$path, out, step = "maps", keep_work = TRUE,      # a few minutes
                     mask = "D:/masks/river_Mbalmayo.tif", mask_value = 1, overwrite = TRUE)
```

A polygon mask (GeoPackage) can be rasterised first, e.g. with
[`terra::rasterize()`](https://rspatial.github.io/terra/reference/rasterize.html).

### The two passes

1.  `step = "cells"`, mosaic by mosaic, on GPU (the long pass): DINOv3
    on the whole mosaic, then, for every cell, the 64 principal axes of
    the 384 features and the colour (gcc, rcc, brightness), written in
    `work_dir` (int16, 67 bands, about 6 times smaller than the
    features; ~0.6 GB per date for 300 ha).
2.  `step = "maps"`, site by site, by blocks of `block` x `block` cells:
    the series of every cell through the TempCNN, the probabilities of
    every date, written in the maps. A few minutes. Memory: about
    block^2 x dates x 270 bytes (128: ~70 MB for 16 dates).

`step = "all"` (default) runs both. Pass 1 files are deleted at the end
unless `keep_work = TRUE`.

## Labels of crowns from the maps

``` r

q <- cia_pheno_crowns_from_maps("D:/Mbalmayo/canobs_results/phenology/maps_Mbalmayo", "D:/IA_train/couronnes_Mbalmayo.gpkg",
                                "D:/Mbalmayo/canobs_results/phenology/pheno_Mbalmayo_maps.xlsx", id_col = "id")
```

Each cell whose centre is in the crown gets a label (L, D or F,
thresholds of the pixel model), then the crown gets its label from the
shares of D, F and L cells: F if enough F cells; else DL if enough D and
enough L cells; else D if enough D cells; else L (shares tuned on the
reference labels). By spatial cross-validation, the same F1 as
[`cia_pheno_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns.md)
for the flush, 0.04 less for D, 0.2 less for DL.

## Time, disk, memory

Measured on a laptop GPU (RTX 2000 Ada, 8 GB), 200 m x 200 m and 9
dates:

| Step | Time |
|----|----|
| [`cia_pheno_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns.md), 35 crowns | 77 s (about 2 s per ha and date) |
| [`cia_pheno_maps()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_maps.md), 0.8 m | 79 s (about 2 s per ha and date) |
| [`cia_pheno_crowns_from_maps()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns_from_maps.md) | 3 s |

The time grows with the area of the mosaics and the number of dates (not
with the number of crowns, almost). An observatory of 300 ha: about 10
min per date and per function on this GPU. On CPU, 10 to 50 times more.
Lower `batch_size` if the GPU runs out of memory.

## Large series: several GPUs, a cluster

Each function restarts where it stopped. Pass 1 (the long one) can be
shared between computers, GPUs or cluster nodes with `shard = "i/n"`
(first is 0): the job i takes the mosaics i, i + n, i + 2n… They share
the same output folder.

``` r

# GPU 0 and GPU 1 (two R sessions, or two computers on the same network folder)
cia_pheno_maps(m$path, out, step = "cells", shard = "0/2", device = "cuda:0")
cia_pheno_maps(m$path, out, step = "cells", shard = "1/2", device = "cuda:1")
# then, once both are done
cia_pheno_maps(m$path, out, step = "maps")
```

Without R, on a SLURM cluster: `inst/slurm/pheno_maps_array.sh` (a job
array for pass 1, one job for pass 2):

    python -m canobsia pheno-maps @mosaiques.txt -o /path/maps --step cells --shard 3/8
    python -m canobsia pheno-maps @mosaiques.txt -o /path/maps --step maps --mask river.tif --mask-value 1

Mosaics on a slow network drive: `cache_dir =` in
[`cia_pheno_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns.md)
copies each mosaic to a local folder before reading it.
