# Training data

How the training data of the phenophase models were made, and how to
make new ones (another site, new reference labels) to retrain them.

The reference labels themselves, all made by Ninon Besson, are
**confidential**: no file of labels is in the package or in its GitHub
repository. For a request, write to the maintainer of the package, who
answers case by case. The steps below apply to your own labels as well;
keep them outside the folder of the repository.

## Features of fixed pixels of tree crowns over series of mosaics

Separate steps, each one writing a file that can be checked before the
next one. The commented script `inst/scripts/donnees_entrainement.R` (in
French) chains them:

``` r

mos <- cia_list_mosaics("//server/WORK/canobs/Bouamir/ORTHO_aligned", from = "2024-01-01")  # headers only
cr  <- cia_crowns_table("crowns.gpkg")                                  # attributes + areas
sel <- cia_stratify(cr, by = "tx_sp_lvl", n = 30)                       # strata: species, status...
cia_sample_pixels("crowns.gpkg", "points.gpkg", id_col = "id", ids = sel$id, n_per_crown = 20)  # fixed pixels
cia_extract(mos$path, "points.gpkg", "features", id_col = "point_id", keep_cols = "id",
            backbones = c("dinov2_vits14", "dinov3_vits16"), resolution = 0.05, cache_dir = "D:/cache")
d <- cia_read_crowns("features/dinov2_vits14")                          # then filtering, in the script
```

The pixels are drawn once (grid of 1 m inside the crown eroded by 2 m,
up to 20 per crown) and take, at every date, the features of the cell
that contains them: every pixel has a time series.
[`cia_extract()`](https://ppierre22.github.io/canobsIA/reference/cia_extract.md)
writes one Parquet file per mosaic and backbone
(`point_id, id, date, row, col, x, y, dist_edge, R, G, B, valid_frac, f000...`)
without writing the feature maps; each mosaic is copied once to
`cache_dir` for all the backbones, then deleted. The call can be run
again after an interruption: what is done is skipped; the parameters of
the run (`run.json`: backbone, fingerprint of the weights, tile, stride,
resolution, precision, points file…) are checked at every restart, so
that a run never mixes incomparable data. Without R, on a GPU cluster:
`python -m canobsia extract ...` (see `inst/slurm/extract_array.sh`).

## Retraining the phenophase models

The scripts of the retraining, in French, are in
`inst/scripts/reentrainement/` (numbered in their order: 07 extraction
of the features of all the crowns and dates, 08 to 15 the regressions
and their tests, 16 to 19 the TempCNN and the pixel model, 20 and 21 the
tests of the package functions). The steps, briefly:

1.  reference labels (Excel files, one sheet per site, one column per
    date) put in long form, one row per crown x date, with the code
    PPfoliar (L, D, F, D-L, …);
2.  [`cia_extract()`](https://ppierre22.github.io/canobsIA/reference/cia_extract.md)
    of the cells of every crown on every mosaic (DINOv3 ViT-S/16, 5 cm,
    tiles of 512 px every 128 px, fp16), with
    [`cia_read_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_read_crowns.md)
    to read them;
3.  per crown and date: mean of the 384 features and of the colour (gcc,
    rcc, brightness) of the cells entirely in the mosaic, at least 3
    cells;
4.  spatial folds (groups of neighbouring crowns), TempCNN trained on 4
    folds, tested on the 5th, thresholds tuned for the F1 of each class;
5.  final model trained on folds 1 to 4, stopped and thresholds tuned on
    fold 5, saved as `.npz` (weights, without pickle) and `.json`
    (inputs, thresholds, F1) in `inst/python/canobsia/models/`, where
    [`cia_models()`](https://ppierre22.github.io/canobsIA/reference/cia_models.md)
    finds it.

See the tutorial “The models and how they were trained” for the choices
and their tests.
