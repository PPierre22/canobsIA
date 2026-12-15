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

Two modes:

| | `mode = "legacy"` | `mode = "v2"` (default) |
|---|---|---|
| Use | apply the current deciduousness regression, trained on these features | new analyses, regression to be retrained |
| Blending of overlapping tiles | weighted **sum** (uint8 counter truncates the Gaussian weights) | weighted **mean** |
| Input of DINOv2 | raw 0-255 values | 0-1 then ImageNet mean / std |
| Scale of the values | min-max per mosaic over the 384 bands, uint8 | physical units, same for all mosaics (int16 x 1/500, or float32) |
| Position of the tokens | first token row one patch (14 px) too high | exact |
| Nodata | none | alpha band / nodata / black pixels |
| Memory | whole map in RAM | rolling buffer (strips) |
| Output | `<mosaic>_feat.tif` | `<mosaic>_feat_v2.tif` |
| Extra dependency | torchgeo >= 0.5, < 0.8 | none |

The legacy mode is checked by a test (`inst/python/tests/test_features_legacy.py`) that runs the original script of
`legacy/DL_pheno` and the port on the same mosaics, and requires identical files.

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
