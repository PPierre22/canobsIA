# canobsIA

[![Licence
MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](https://ppierre22.github.io/canobsIA/LICENSE.md)

**Website: <https://ppierre22.github.io/canobsIA/>**
([tutorials](https://ppierre22.github.io/canobsIA/articles/index.html),
[list of the
functions](https://ppierre22.github.io/canobsIA/reference/index.html))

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
- **Segmentation of the tree crowns, if you have none.**
  [`cia_crowns_segmentation()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_segmentation.html)
  draws the outlines of the visible crowns of an orthomosaic with the
  pretrained models of
  [CanopyRS](https://github.com/hugobaudchon/CanopyRS), ported here to
  Windows (optional, installed apart), and
  [`cia_crowns_vote()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_vote.html)
  keeps the crowns found again at several dates.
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

# ---- optional: segmentation of the tree crowns, cia_crowns_segmentation() ----
canobsIA::cia_canopyrs_setup("D:/canopyrs")      # once: 4 GB in a folder of its own
```

[`cia_setup()`](https://ppierre22.github.io/canobsIA/reference/cia_setup.md)
reuses the conda installed by
[`canobsR::canobs_setup()`](https://umr-amap.github.io/canobsR/reference/canobs_setup.html)
if there is one. DINOv3 is downloaded at first use (Hugging Face); for
computers without internet,
[`cia_download_weights()`](https://ppierre22.github.io/canobsIA/reference/cia_download_weights.md).
An NVIDIA GPU is strongly advised: about 2 s per hectare and date on a
laptop GPU (RTX 2000 Ada, 8 GB).

The phenophase models of the package read the features of DINOv3
(ViT-S/16). The features of other vision models can also be computed and
extracted if needed, with the argument `backbone` of
[`cia_features()`](https://ppierre22.github.io/canobsIA/reference/cia_features.md)
(feature maps) and `backbones` of
[`cia_extract()`](https://ppierre22.github.io/canobsIA/reference/cia_extract.md)
(features of crowns or pixels): DINOv2, larger versions of DINOv3,
models fine-tuned on plants or on satellite images.
[`cia_backbones()`](https://ppierre22.github.io/canobsIA/reference/cia_backbones.md)
lists them. Details: [installation
guide](https://ppierre22.github.io/canobsIA/articles/Installation-guide.html).

## A typical run

The aligned orthomosaics of canobsR of a site, in one folder, named with
their date (`20241212_Mbalmayo_ORTHO_aligned_local.tif`); the crowns in
a GeoPackage with an identifier:

``` r

library(canobsIA)
mos    <- "D:/Mbalmayo/ORTHO_aligned"             # at least 5 dates per site
crowns <- "D:/Mbalmayo/crowns_Mbalmayo.gpkg"      # polygons + an identifier column
out    <- "D:/Mbalmayo/canobs_results/phenology"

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
([tutorial](https://ppierre22.github.io/canobsIA/articles/Phenophases.html)).

The result on a small area of Mbalmayo (Cameroon), from December 2024 to
May 2025: the orthomosaic of each date (top) and the map of phenophases
made by
[`cia_pheno_maps()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_maps.md)
(bottom). Green: leafy (L); red: leafless (D); blue: flush (F); the dark
areas are those where the model hesitates.

![Orthomosaics and maps of phenophases of a small area of Mbalmayo, 12
dates](reference/figures/Mbalmayo_polygone_01.gif)

Orthomosaics and maps of phenophases of a small area of Mbalmayo, 12
dates

### Without crowns: segmentation

If the site has no crown polygons yet,
[`cia_crowns_segmentation()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_segmentation.md)
draws those that are visible on each orthomosaic, and
[`cia_crowns_vote()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_vote.md)
keeps those that are found again at several dates. The first one runs
[CanopyRS](https://github.com/hugobaudchon/CanopyRS) (DINO detector,
then SAM 2), which is made for Linux and that canobsIA ported to
Windows. The predicted crowns must be checked before they are used as
references.

``` r

cia_canopyrs_setup("D:/canopyrs")                 # once: 4 GB in a folder of its own
out <- "D:/Mbalmayo/canobs_results/segmentation"

# 0. mosaics: the paths of the RGB orthomosaics (.tif), one per date; here, all those of a folder that holds
#    the area of interest cut out of each aligned mosaic (the tutorial shows how to cut it)
mosaics <- cia_list_mosaics("D:/Mbalmayo/ORTHO_area")$path
# 1. the crowns of each date: one GeoPackage per mosaic
s <- cia_crowns_segmentation(mosaics, file.path(out, "crowns"), model = "canopyrs")
# 2. the crowns found again at several dates: one GeoPackage for the site
v <- cia_crowns_vote(s, file.path(out, "Mbalmayo_crowns_vote.gpkg"))
```

When a date is added, only the new mosaic goes through the model: see
the tutorial [Segmentation of tree
crowns](https://ppierre22.github.io/canobsIA/articles/Crowns-segmentation.html).
Example at Mbalmayo: the orthomosaic of 13 February 2025 (top) and the
310 crowns kept by the vote between 12 dates (bottom).

![Orthomosaic of a small area of Mbalmayo, and its tree crowns drawn by
the vote between 12 dates](reference/figures/crowns_segmentation.jpg)

Orthomosaic of a small area of Mbalmayo, and its tree crowns drawn by
the vote between 12 dates

## What you get

With the paths of the examples above, one folder of results per site,
with one subfolder per type of result:

    canobs_results/
      phenology/
        pheno_crowns.xlsx             one sheet per site (rows: crowns, columns: dates, cells L; D; F; L/D;),
                                      sheet "probabilites" (one row per crown x date), sheet "lisez-moi"
        pheno_crowns_features/        DINOv3 features of the crowns, one Parquet file per mosaic (reused)
        maps/
          <mosaic>_pheno.tif          P_L, P_D, P_F at 0.8 m, one file per date, with overviews
          _work/                      pass 1 of the maps (deleted at the end unless keep_work = TRUE)
        pheno_crowns_maps.csv         one row per crown x date: shares of D, F and L cells, label
      segmentation/
        crowns/
          <mosaic>_crowns.gpkg        crowns of one date: outline, scores, area (reused when a date is added)
        Mbalmayo_crowns_vote.gpkg     crowns found again at several dates: outline, number of dates, last date seen

These names are only a suggestion: each function writes where its
arguments say.

## Functions

| Group | Function | What it does |
|----|----|----|
| Installation | [`cia_setup()`](https://ppierre22.github.io/canobsIA/reference/cia_setup.html) | installs the Python environment of canobsIA |
|  | [`cia_selftest()`](https://ppierre22.github.io/canobsIA/reference/cia_selftest.html) | self-test of the Python environment |
|  | [`cia_info()`](https://ppierre22.github.io/canobsIA/reference/cia_info.html) | versions of the Python environment, GPU |
|  | [`cia_config()`](https://ppierre22.github.io/canobsIA/reference/cia_config.html) | configuration saved by [`cia_setup()`](https://ppierre22.github.io/canobsIA/reference/cia_setup.md) |
|  | [`cia_download_weights()`](https://ppierre22.github.io/canobsIA/reference/cia_download_weights.html) | saves the weights of backbones for computers without internet |
|  | [`cia_openmp_report()`](https://ppierre22.github.io/canobsIA/reference/cia_openmp_report.html) | diagnosis of the OpenMP runtimes (OMP: Error \#15) |
| Mosaics | [`cia_list_mosaics()`](https://ppierre22.github.io/canobsIA/reference/cia_list_mosaics.html) | lists the orthomosaics of folders, with their dates and grids |
|  | [`cia_crop_mosaic()`](https://ppierre22.github.io/canobsIA/reference/cia_crop_mosaic.html) | crop of a small area of a mosaic, for tests |
| **Phenophases** | [`cia_models()`](https://ppierre22.github.io/canobsIA/reference/cia_models.html) | phenophase models stored in the package, with their F1 |
|  | [`cia_pheno_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns.html) | phenophase of every crown and date (Excel or CSV) |
|  | [`cia_pheno_maps()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_maps.html) | maps of the probabilities of L, D and F (masks, fine grid, shards) |
|  | [`cia_pheno_crowns_from_maps()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns_from_maps.html) | phenophase of crowns read on the maps |
| Segmentation of crowns (optional) | [`cia_canopyrs_setup()`](https://ppierre22.github.io/canobsIA/reference/cia_canopyrs_setup.html) | installs CanopyRS in a folder of its own |
|  | [`cia_crowns_segmentation()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_segmentation.html) | segmentation: outlines of the visible tree crowns of orthomosaics (CanopyRS) |
|  | [`cia_crowns_vote()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_vote.html) | crowns found again at several dates: one GeoPackage per site |
| Feature maps | [`cia_features()`](https://ppierre22.github.io/canobsIA/reference/cia_features.html) | feature maps (DINOv2 / DINOv3 tokens) of orthomosaics |
|  | [`cia_backbones()`](https://ppierre22.github.io/canobsIA/reference/cia_backbones.html) | vision models available |
|  | [`cia_compare()`](https://ppierre22.github.io/canobsIA/reference/cia_compare.html) | compares configurations before a large computation |
|  | [`cia_benchmark()`](https://ppierre22.github.io/canobsIA/reference/cia_benchmark.html) | test bench of the feature maps on a real mosaic |
| Deciduousness (first model of DL_pheno) | [`cia_predict_deciduousness()`](https://ppierre22.github.io/canobsIA/reference/cia_predict_deciduousness.html) | maps of deciduousness from feature maps |
|  | [`cia_coefs()`](https://ppierre22.github.io/canobsIA/reference/cia_coefs.html) | coefficient sets of the deciduousness regression |
| Training data | [`cia_crowns_table()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_table.html) | attribute table of the crowns |
|  | [`cia_stratify()`](https://ppierre22.github.io/canobsIA/reference/cia_stratify.html) | stratified selection of crowns |
|  | [`cia_sample_pixels()`](https://ppierre22.github.io/canobsIA/reference/cia_sample_pixels.html) | fixed sample of pixels in each crown |
|  | [`cia_extract()`](https://ppierre22.github.io/canobsIA/reference/cia_extract.html) | features of pixels or crowns over series of mosaics (Parquet) |
|  | [`cia_extract_status()`](https://ppierre22.github.io/canobsIA/reference/cia_extract_status.html) | state of the extraction runs of a folder |
|  | [`cia_read_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_read_crowns.html) | reads the features written by [`cia_extract()`](https://ppierre22.github.io/canobsIA/reference/cia_extract.md) |

Each function links to its help page, on the [reference
page](https://ppierre22.github.io/canobsIA/reference/index.html) of the
website; the same pages open in R with
[`?cia_pheno_maps`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_maps.md)
or
[`help(package = "canobsIA")`](https://ppierre22.github.io/canobsIA/reference).

## Documentation

- [Installation](https://ppierre22.github.io/canobsIA/articles/Installation-guide.html)
- [Phenophases of crowns and maps of
  phenophases](https://ppierre22.github.io/canobsIA/articles/Phenophases.html):
  typical run, Excel output, masks, fine grid, time and disk, GPUs and
  clusters
- [Segmentation of tree
  crowns](https://ppierre22.github.io/canobsIA/articles/Crowns-segmentation.html):
  a new site, then a new date on a site already processed
- [The models and how they were
  trained](https://ppierre22.github.io/canobsIA/articles/Models.html)
- [Feature
  maps](https://ppierre22.github.io/canobsIA/articles/Feature-maps.html):
  DINOv2 / DINOv3 feature maps, backbones, deciduousness
- [Training
  data](https://ppierre22.github.io/canobsIA/articles/Training-data.html):
  features of crowns over series of mosaics, retraining
- [Reference](https://ppierre22.github.io/canobsIA/reference/index.html):
  the list of all the functions, with one help page per function

## Citation

Ploton P., Tulet H., Besson N. (2026). canobsIA: phenophases of tree
crowns from time series of drone orthomosaics. R package version 0.4.0.
<https://github.com/PPierre22/canobsIA>

## Origin and credits

All the reference labels that the phenophase models were trained on were
made by **Ninon Besson**. They are confidential and are not distributed
with the package (see [Training
data](https://ppierre22.github.io/canobsIA/articles/Training-data.html)).

The deep learning work comes from **DL_pheno**, developed by **Hadrien
Tulet** (CIRAD) from 2025 to 2026: feature maps of orthomosaics with
DINOv2, segmentation of phenophases with fine-tuned backbones, training
on Mbalmayo, Paracou and Bouamir. Its code is kept, with its git history
and its author, in `legacy/DL_pheno/`, and is reused here with his
agreement. The bridge between R and Python (separate process, JSON
calls, conda environment) follows the design of canobsR (Hugo Leblanc,
Hadrien Tulet, Pierre Ploton).

The segmentation of crowns is the work of the authors of
[CanopyRS](https://github.com/hugobaudchon/CanopyRS) (Hugo Baudchon and
co-authors), with detrex, detectron2, SAM 2 (Meta) and geodataset.
canobsIA only calls it and ported it to Windows, without changing its
code or its weights. If you use it, please cite their paper: Baudchon H.
et al. (2026). [SelvaBox: A high-resolution dataset for tropical tree
crown detection](https://openreview.net/forum?id=GH7z1RURL6). ICLR 2026.

Pretrained weights keep their own licences: DINOv2, CanopyRS and SAM 2,
Apache-2.0; DINOv3, DINOv3 License (Meta).

## Licence, help

MIT licence (`LICENSE.md`). Questions and bugs:
<https://github.com/PPierre22/canobsIA/issues>, with the output of
[`cia_info()`](https://ppierre22.github.io/canobsIA/reference/cia_info.md).
