# canobsIA

Deep learning analyses of the RGB orthomosaics of the [canobs](https://www.canobs.net) drone observatories.

canobsIA takes the orthomosaics produced by [canobsR](https://github.com/umr-amap/canobsR) and computes, with
vision foundation models:

- **feature maps** (DINOv2 tokens written as a georeferenced multi-band GeoTIFF): the heavy step, on GPU;
- *(to come)* **maps of crown deciduousness**, predicted from the feature maps by a pretrained regression;
- *(to come)* **segmentation of the phenophases** (leafy / leafless / flushing) with the fine-tuned models of
  DL_pheno.

It is kept apart from canobsR on purpose: its Python environment (torch, CUDA, timm: several GB) is much heavier
than the one of canobsR, and only the computers that run these analyses need it.

## Design

Same design as canobsR: an R package that ships a Python package and runs it in a separate process.

```
canobsIA/
├── R/                     R package: cia_setup(), cia_features(), ...
├── inst/python/canobsia/  Python package (the computations): python -m canobsia ...
│   ├── features/v2.py         feature maps, corrected version
│   ├── features/legacy.py     exact port of feature_maps_gen.py of DL_pheno
│   ├── backbones.py           frozen backbones (DINOv2 ViT-S/14, ViT-B/14)
│   ├── mosaics.py             discovery of the canobsR orthomosaics (date read in the name), crops
│   └── tiling.py              sliding windows, Gaussian blending
├── inst/python/tests/     tests of the Python package (pytest)
└── legacy/DL_pheno/       code of DL_pheno (Hadrien Tulet), imported with its git history
```

- Python never runs inside the R session (no reticulate): R (terra, sf) and Python (GDAL, PROJ, CUDA) would load
  conflicting libraries, and a crash of the GPU would take R down. R writes the arguments in a JSON file, runs
  `python -m canobsia call ...`, and reads the result.
- The same computations run without R on a GPU server:
  `python -m canobsia features <mosaics> -o <out_dir> --device cuda`.
- Model weights are never stored in git. DINOv2 is downloaded by timm from the Hugging Face Hub at first use, or
  read from a local file (`weights =`).

## Installation

```r
remotes::install_github("PPierre22/canobsIA")
canobsIA::cia_setup()          # conda environment "canobsia": Python, rasterio, torch (GPU or CPU), timm
```

`cia_setup()` reuses the conda installed by `canobsR::canobs_setup()` if there is one. It installs the CUDA build of
torch when an NVIDIA GPU is found (`gpu = "cpu"` to force the CPU build; `torch_index =` to choose the CUDA
version).

## Feature maps

```r
library(canobsIA)
# a small area first (5000 x 5000 px = 250 m at 5 cm): a few minutes on a GPU
crop <- cia_crop_mosaic("C:/R_projects/canobsIA_data/20260105_Bouamir_ORTHO_aligned_local.tif", size = 5000)
cia_features(crop$output, "C:/R_projects/canobsIA_data/features")

# then whole series of mosaics
res <- cia_features("D:/canobs/Bouamir/ORTHO_aligned", "D:/canobs/Bouamir/FEATURES", mode = "v2")
feat <- terra::rast(res$output[1])   # 384 bands, 1/14 of the resolution of the mosaic
```

Modes:

| | `mode = "legacy_norm"` | `mode = "v2"` (default) |
|---|---|---|
| Use | apply the current deciduousness regression, trained on these features | new analyses, regression to be retrained |
| Blending of overlapping tiles | weighted **sum** (uint8 counter truncates the Gaussian weights) | weighted **mean** |
| Input of DINOv2 | 0-255 values then ImageNet mean x 255 / std x 255 | 0-1 then ImageNet mean / std |
| Scale of the values | min-max per mosaic over the 384 bands, uint8 | physical units, same for all mosaics (int16 x 1/500, or float32) |
| Position of the tokens | first token row one patch (14 px) too high | exact |
| Nodata | none | alpha band / nodata / black pixels |
| Memory | whole map in RAM | rolling buffer (strips) |
| Output | `<mosaic>_feat.tif` | `<mosaic>_feat_v2.tif` |
| Extra dependency | torchgeo >= 0.5, < 0.8 | none |

`mode = "legacy_norm"` reproduces the current `feature_maps_gen.py` of DL_pheno (version of 2026-12-15, same values,
except a band along the east edge of the mosaic, as that of 2026-11-26 on which the regression of H. Tulet was
trained). `mode = "legacy"` reproduces its version of
2026-11-30, where the tiles went raw to DINOv2 (almost all the bands are 0 after the min-max): kept only to reproduce
maps made with that version. The three versions are checked by tests (`inst/python/tests/test_features_legacy.py`)
that run the original scripts (`legacy/DL_pheno`, `legacy/DL_pheno_versions`) and the port on the same mosaics, and
require identical files.

## Backbones

`cia_backbones()` lists the vision models: DINOv2 (ViT-S/B/L 14, with or without registers), DINOv2 ViT-B/14 reg4
fine-tuned on plants by Pl@ntNet (PlantCLEF 2024, local weights), DINOv3 (ViT-S/S+/B/L 16 on web images, ViT-L/16 on
satellite images). Every function takes `backbone =`, `tile_size =`, `stride =` and `resolution =` (pixel size seen
by the model, resampled on the fly). For computers without internet, `cia_download_weights(backbones, dir)` then
`weights_dir = dir` (or `CANOBSIA_WEIGHTS_DIR`).

`cia_compare(mosaic, out_dir)` compares configurations (backbones, strides) on two crops of a mosaic before a large
computation: time extrapolated to the whole mosaic, periodic pattern at the stride, sensitivity to the position of
the tiles, size of the data.

## Training data: features of fixed pixels of tree crowns over series of mosaics

Separate steps, each one writing a file that can be checked before the next one. The commented script
`inst/scripts/donnees_entrainement.R` (in French) chains them:

```r
mos <- cia_list_mosaics("//server/WORK/canobs/Bouamir/ORTHO_aligned", from = "2024-01-01")  # headers only
cr  <- cia_crowns_table("crowns.gpkg")                                  # attributes + areas
sel <- cia_stratify(cr, by = "tx_sp_lvl", n = 30)                       # strata: species, status...
cia_sample_pixels("crowns.gpkg", "points.gpkg", id_col = "id", ids = sel$id, n_per_crown = 20)  # fixed pixels
cia_extract(mos$path, "points.gpkg", "features", id_col = "point_id", keep_cols = "id",
            backbones = c("dinov2_vits14", "dinov3_vits16"), resolution = 0.05, cache_dir = "D:/cache")
d <- cia_read_crowns("features/dinov2_vits14")                          # then filtering, in the script
```

The pixels are drawn once (grid of 1 m inside the crown eroded by 2 m, up to 20 per crown) and take, at every date,
the features of the cell that contains them: every pixel has a time series. `cia_extract()` writes one Parquet file
per mosaic and backbone (`point_id, id, date, row, col, x, y, dist_edge, R, G, B, valid_frac, f000...`) without
writing the feature maps; each mosaic is copied once to `cache_dir` for all the backbones, then deleted. The call can
be run again after an interruption: what is done is skipped; the parameters of the run (`run.json`: backbone,
fingerprint of the weights, tile, stride, resolution, precision, points file...) are checked at every restart, so
that a run never mixes incomparable data. Without R, on a GPU cluster: `python -m canobsia extract ...`
(see `inst/slurm/extract_array.sh`).

## Development

```bash
cd inst/python
PYTHONPATH=. python -P -m pytest tests
```

```r
devtools::document()   # man pages from the roxygen comments
devtools::test()
```

## Origin and credits

The deep learning work comes from **DL_pheno**, developed by **Hadrien Tulet** (CIRAD) from 2025 to 2026: feature
maps of orthomosaics with DINOv2, segmentation of phenophases with fine-tuned DINOv2, DINOv3, DOFA, Prithvi and
SkySense backbones, training on the sites of Mbalmayo, Paracou and Bouamir. Its code is kept, with its git history
and its author, in `legacy/DL_pheno/`, and is reused here with his agreement.

The bridge between R and Python (separate process, JSON calls, conda environment) follows the design of canobsR
(Hugo Leblanc, Hadrien Tulet, Pierre Ploton).

Pretrained weights keep their own licences: DINOv2, Apache-2.0; DINOv3, DINOv3 License (Meta, access on request);
Prithvi, Apache-2.0; DOFA, see its repository.

## Licence

MIT (see `LICENSE.md`).
