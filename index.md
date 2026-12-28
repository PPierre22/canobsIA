# canobsIA

[![Licence
MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](https://ppierre22.github.io/canobsIA/LICENSE.md)

**Phenophases of every tree crown, and maps of phenophases, from the
time series of drone orthomosaics of forest canopies.**

canobsIA takes the series of orthomosaics made by
[canobsR](https://github.com/umr-amap/canobsR) for the
[canobs](https://www.canobs.net) drone observatories (RGB flights over
the same canopy every two weeks, for years) and predicts, with a vision
foundation model (DINOv3) and a small temporal network (TempCNN), the
phenophase of the canopy at every date: **L** leafy, **D** leafless,
**F** flush (new leaves), and, for tree crowns, **DL** partly leafless
(written `L/D` in the files of reference labels).

## Why canobsIA

- **Labels per crown, or maps.** One label per crown and date, written
  as an Excel file like the files of reference labels (one sheet per
  site, one row per crown, one column per date), or maps of the
  probabilities of L, D and F over the whole observatory, at 0.8 m (or
  0.4 m).
- **A model trained on the reference labels of the observatories.** 127
  764 labelled crown x dates at Bouamir and Mbalmayo; reliability
  measured by spatial cross-validation (the tested crowns are never seen
  in training), see the table below.
- **Only the images.** The model reads each date with the 2 images
  before and the 2 after (about +-1 month). It uses neither the date,
  nor the species, nor the site.
- **Made for big series.** GPU, runs that restart where they stopped,
  work shared between GPUs or the nodes of a cluster (`shard`), mosaics
  on network drives (`cache_dir`), masks of the non-forest areas (river,
  rocks).
- **Easy to install.** A thin R package; its Python part (canobsia:
  torch, timm) runs in a separate process, in its own conda environment
  installed by one function, apart from the lighter environment of
  canobsR.

| Model ([`cia_models()`](https://ppierre22.github.io/canobsIA/reference/cia_models.md)) | Output | F1 D | F1 F | F1 DL |
|----|----|----|----|----|
| `tempcnn_couronne` | label per crown x date | 0.829 | 0.670 | 0.521 |
| `tempcnn_pixel` | maps, and labels of crowns read on the maps | 0.788 | 0.668 | 0.309 |

F1: harmonic mean of the precision and the recall of the class, by
spatial cross-validation on the reference labels (5 folds of groups of
neighbouring crowns). L, the most frequent class (84 % of the labels),
has F1 \> 0.93.

## Installation

The minimum, once per computer:

``` r

install.packages("remotes")
remotes::install_github("PPierre22/canobsIA")
canobsIA::cia_setup()      # Python environment "canobsia": torch (CUDA if an NVIDIA GPU is found), timm
canobsIA::cia_selftest()   # checks the environment, at any time
canobsIA::cia_info()       # versions, GPU seen or not
```

[`cia_setup()`](https://ppierre22.github.io/canobsIA/reference/cia_setup.md)
reuses the conda installed by
[`canobsR::canobs_setup()`](https://umr-amap.github.io/canobsR/reference/canobs_setup.html)
if there is one. DINOv3 is downloaded at first use (Hugging Face); for
computers without internet,
[`cia_download_weights()`](https://ppierre22.github.io/canobsIA/reference/cia_download_weights.md).
An NVIDIA GPU is strongly advised: about 2 s per hectare and date on a
laptop GPU (RTX 2000 Ada, 8 GB). Details: [installation
guide](https://ppierre22.github.io/canobsIA/vignettes/Installation-guide.Rmd).

## A typical run

The aligned orthomosaics of canobsR of a site, in one folder, named with
their date (`20241212_Mbalmayo_ORTHO_aligned_local.tif`); the crowns in
a GeoPackage with an identifier:

``` r

library(canobsIA)
mos    <- "D:/Mbalmayo/ORTHO_aligned"             # at least 5 dates per site
crowns <- "D:/Mbalmayo/crowns_Mbalmayo.gpkg"      # polygons + an identifier column
out    <- "D:/Mbalmayo/PHENO"

# 0. the mosaics found, in date order
m0 <- cia_list_mosaics(mos, from = "2024-11-01", to = "2025-06-30")
# 1. a label for every crown and date: Excel file like the files of reference labels
p <- cia_pheno_crowns(m0$path, crowns, file.path(out, "pheno_crowns.xlsx"), id_col = "id",
                      keep_cols = "tx_sp_lvl")
# 2. maps of the probabilities of L, D and F at 0.8 m, without the river
m <- cia_pheno_maps(m0$path, file.path(out, "maps"), mask = "D:/Mbalmayo/mask_river.tif", mask_value = 1)
# 3. labels of crowns read on the maps
q <- cia_pheno_crowns_from_maps(file.path(out, "maps"), crowns, file.path(out, "pheno_crowns_maps.csv"),
                                id_col = "id")
```

1.  [`cia_pheno_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns.md)
    extracts the DINOv3 features of the cells of every crown on every
    mosaic (the long step, kept in a folder next to the output: run it
    again with more mosaics and only the new ones are computed), then
    gives each crown x date a label and the probabilities of the 4
    classes.
2.  [`cia_pheno_maps()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_maps.md)
    covers each whole mosaic (overlapping tiles, no gap, no seam) and
    writes one GeoTIFF per date: 3 bands P(L), P(D), P(F) x 254 (uint8,
    255 = nodata). `fine = TRUE` for 0.4 m (4 times longer).
3.  [`cia_pheno_crowns_from_maps()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns_from_maps.md)
    labels the crowns from the cells of the maps inside them: useful for
    crowns drawn after the maps, but a little less reliable for D and DL
    than step 1, which reads the whole crown.

Without R, on a GPU server or a cluster:
`python -m canobsia call pheno maps ...`, and `shard = "i/n"` to share
the mosaics between jobs
([tutorial](https://ppierre22.github.io/canobsIA/vignettes/Phenophases.Rmd)).

## What you get

    PHENO/
      pheno_crowns.xlsx             one sheet per site (rows: crowns, columns: dates, cells L; D; F; L/D;),
                                    sheet "probabilites" (one row per crown x date), sheet "lisez-moi"
      pheno_crowns_features/        DINOv3 features of the crowns, one Parquet file per mosaic (reused)
      maps/
        <mosaic>_pheno.tif          P_L, P_D, P_F at 0.8 m, one file per date, with overviews
        _work/                      pass 1 of the maps (deleted at the end unless keep_work = TRUE)
      pheno_crowns_maps.csv         one row per crown x date: shares of D, F and L cells, label

## Functions

| Group | Function | What it does |
|----|----|----|
| Installation | [`cia_setup()`](https://ppierre22.github.io/canobsIA/reference/cia_setup.md) | installs the Python environment of canobsIA |
|  | [`cia_selftest()`](https://ppierre22.github.io/canobsIA/reference/cia_selftest.md) | self-test of the Python environment |
|  | [`cia_info()`](https://ppierre22.github.io/canobsIA/reference/cia_info.md) | versions of the Python environment, GPU |
|  | [`cia_config()`](https://ppierre22.github.io/canobsIA/reference/cia_config.md) | configuration saved by [`cia_setup()`](https://ppierre22.github.io/canobsIA/reference/cia_setup.md) |
|  | [`cia_download_weights()`](https://ppierre22.github.io/canobsIA/reference/cia_download_weights.md) | saves the weights of backbones for computers without internet |
|  | [`cia_openmp_report()`](https://ppierre22.github.io/canobsIA/reference/cia_openmp_report.md) | diagnosis of the OpenMP runtimes (OMP: Error \#15) |
| Mosaics | [`cia_list_mosaics()`](https://ppierre22.github.io/canobsIA/reference/cia_list_mosaics.md) | lists the orthomosaics of folders, with their dates and grids |
|  | [`cia_crop_mosaic()`](https://ppierre22.github.io/canobsIA/reference/cia_crop_mosaic.md) | crop of a small area of a mosaic, for tests |
| **Phenophases** | [`cia_models()`](https://ppierre22.github.io/canobsIA/reference/cia_models.md) | phenophase models stored in the package, with their F1 |
|  | [`cia_pheno_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns.md) | phenophase of every crown and date (Excel or CSV) |
|  | [`cia_pheno_maps()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_maps.md) | maps of the probabilities of L, D and F (masks, fine grid, shards) |
|  | [`cia_pheno_crowns_from_maps()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns_from_maps.md) | phenophase of crowns read on the maps |
| Feature maps | [`cia_features()`](https://ppierre22.github.io/canobsIA/reference/cia_features.md) | feature maps (DINOv2 / DINOv3 tokens) of orthomosaics |
|  | [`cia_backbones()`](https://ppierre22.github.io/canobsIA/reference/cia_backbones.md) | vision models available |
|  | [`cia_compare()`](https://ppierre22.github.io/canobsIA/reference/cia_compare.md) | compares configurations before a large computation |
|  | [`cia_benchmark()`](https://ppierre22.github.io/canobsIA/reference/cia_benchmark.md) | test bench of the feature maps on a real mosaic |
| Deciduousness (first model of DL_pheno) | [`cia_predict_deciduousness()`](https://ppierre22.github.io/canobsIA/reference/cia_predict_deciduousness.md) | maps of deciduousness from feature maps |
|  | [`cia_coefs()`](https://ppierre22.github.io/canobsIA/reference/cia_coefs.md) | coefficient sets of the deciduousness regression |
| Training data | [`cia_crowns_table()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_table.md) | attribute table of the crowns |
|  | [`cia_stratify()`](https://ppierre22.github.io/canobsIA/reference/cia_stratify.md) | stratified selection of crowns |
|  | [`cia_sample_pixels()`](https://ppierre22.github.io/canobsIA/reference/cia_sample_pixels.md) | fixed sample of pixels in each crown |
|  | [`cia_extract()`](https://ppierre22.github.io/canobsIA/reference/cia_extract.md) | features of pixels or crowns over series of mosaics (Parquet) |
|  | [`cia_extract_status()`](https://ppierre22.github.io/canobsIA/reference/cia_extract_status.md) | state of the extraction runs of a folder |
|  | [`cia_read_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_read_crowns.md) | reads the features written by [`cia_extract()`](https://ppierre22.github.io/canobsIA/reference/cia_extract.md) |

Each function has its help page:
[`?cia_pheno_maps`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_maps.md),
or
[`help(package = "canobsIA")`](https://ppierre22.github.io/canobsIA/reference).

## Documentation

- [Installation](https://ppierre22.github.io/canobsIA/vignettes/Installation-guide.Rmd)
- [Phenophases of crowns and maps of
  phenophases](https://ppierre22.github.io/canobsIA/vignettes/Phenophases.Rmd):
  typical run, Excel output, masks, fine grid, time and disk, GPUs and
  clusters
- [The models and how they were
  trained](https://ppierre22.github.io/canobsIA/vignettes/Models.Rmd)
- [Feature
  maps](https://ppierre22.github.io/canobsIA/vignettes/Feature-maps.Rmd):
  DINOv2 / DINOv3 feature maps, backbones, deciduousness
- [Training
  data](https://ppierre22.github.io/canobsIA/vignettes/Training-data.Rmd):
  features of crowns over series of mosaics, retraining
- Reference: one help page per function
  ([`help(package = "canobsIA")`](https://ppierre22.github.io/canobsIA/reference),
  folder [`man/`](https://ppierre22.github.io/canobsIA/man))

## Citation

Ploton P., Tulet H. (2026). canobsIA: phenophases of tree crowns from
time series of drone orthomosaics. R package version 0.3.1.
<https://github.com/PPierre22/canobsIA>

## Origin and credits

The deep learning work comes from **DL_pheno**, developed by **Hadrien
Tulet** (CIRAD) from 2025 to 2026: feature maps of orthomosaics with
DINOv2, segmentation of phenophases with fine-tuned backbones, training
on Mbalmayo, Paracou and Bouamir. Its code is kept, with its git history
and its author, in `legacy/DL_pheno/`, and is reused here with his
agreement. The bridge between R and Python (separate process, JSON
calls, conda environment) follows the design of canobsR (Hugo Leblanc,
Hadrien Tulet, Pierre Ploton). Pretrained weights keep their own
licences: DINOv2, Apache-2.0; DINOv3, DINOv3 License (Meta).

## Licence, help

MIT licence (`LICENSE.md`). Questions and bugs:
<https://github.com/PPierre22/canobsIA/issues>, with the output of
[`cia_info()`](https://ppierre22.github.io/canobsIA/reference/cia_info.md).
