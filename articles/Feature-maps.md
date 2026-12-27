# Feature maps

The phenophase functions compute the features they need by themselves.
[`cia_features()`](https://ppierre22.github.io/canobsIA/reference/cia_features.md)
writes the **feature maps** themselves: for every orthomosaic, a
georeferenced multi-band GeoTIFF of the tokens of a frozen vision model
(384 bands for the small models), one value per patch of 14 x 14 pixels
(DINOv2) or 16 x 16 (DINOv3). They are the input of the deciduousness
regression of DL_pheno
([`cia_predict_deciduousness()`](https://ppierre22.github.io/canobsIA/reference/cia_predict_deciduousness.md)),
and can serve other analyses.

``` r

library(canobsIA)
# a small area first (5000 x 5000 px = 250 m at 5 cm): a few minutes on a GPU
crop <- cia_crop_mosaic("C:/R_projects/canobsIA_data/20260105_Bouamir_ORTHO_aligned_local.tif", size = 5000)
cia_features(crop$output, "C:/R_projects/canobsIA_data/features")

# then whole series of mosaics
res <- cia_features("D:/canobs/Bouamir/ORTHO_aligned", "D:/canobs/Bouamir/FEATURES", mode = "v2")
feat <- terra::rast(res$output[1])   # 384 bands, 1/14 of the resolution of the mosaic
```

Modes:

|  | `mode = "legacy_norm"` | `mode = "v2"` (default) |
|----|----|----|
| Use | apply the current deciduousness regression, trained on these features | new analyses, regression to be retrained |
| Blending of overlapping tiles | weighted **sum** (uint8 counter truncates the Gaussian weights) | weighted **mean** |
| Input of DINOv2 | 0-255 values then ImageNet mean x 255 / std x 255 | 0-1 then ImageNet mean / std |
| Scale of the values | min-max per mosaic over the 384 bands, uint8 | physical units, same for all mosaics (int16 x 1/500, or float32) |
| Position of the tokens | first token row one patch (14 px) too high | exact |
| Nodata | none | alpha band / nodata / black pixels |
| Memory | whole map in RAM | rolling buffer (strips) |
| Output | `<mosaic>_feat.tif` | `<mosaic>_feat_v2.tif` |
| Extra dependency | torchgeo \>= 0.5, \< 0.8 | none |

`mode = "legacy_norm"` reproduces the current `feature_maps_gen.py` of
DL_pheno (version of 2026-12-15, same values, except a band along the
east edge of the mosaic, as that of 2026-11-26 on which the regression
of H. Tulet was trained). `mode = "legacy"` reproduces its version of
2026-11-30, where the tiles went raw to DINOv2 (almost all the bands are
0 after the min-max): kept only to reproduce maps made with that
version. The three versions are checked by tests
(`inst/python/tests/test_features_legacy.py`) that run the original
scripts (`legacy/DL_pheno`, `legacy/DL_pheno_versions`) and the port on
the same mosaics, and require identical files.

## Backbones

[`cia_backbones()`](https://ppierre22.github.io/canobsIA/reference/cia_backbones.md)
lists the vision models: DINOv2 (ViT-S/B/L 14, with or without
registers), DINOv2 ViT-B/14 reg4 fine-tuned on plants by <Pl@ntNet>
(PlantCLEF 2024, local weights), DINOv3 (ViT-S/S+/B/L 16 on web images,
ViT-L/16 on satellite images). Every function takes `backbone =`,
`tile_size =`, `stride =` and `resolution =` (pixel size seen by the
model, resampled on the fly). For computers without internet,
`cia_download_weights(backbones, dir)` then `weights_dir = dir` (or
`CANOBSIA_WEIGHTS_DIR`).

`cia_compare(mosaic, out_dir)` compares configurations (backbones,
strides) on two crops of a mosaic before a large computation: time
extrapolated to the whole mosaic, periodic pattern at the stride,
sensitivity to the position of the tiles, size of the data.

## Deciduousness (first model of DL_pheno)

[`cia_predict_deciduousness()`](https://ppierre22.github.io/canobsIA/reference/cia_predict_deciduousness.md)
applies the regression of H. Tulet to feature maps made with
`mode = "legacy_norm"` (the features on which it was trained), with the
coefficient sets listed by
[`cia_coefs()`](https://ppierre22.github.io/canobsIA/reference/cia_coefs.md).
It gives one deciduousness map per mosaic. It is kept for continuity;
the phenophase functions replace it for new analyses.
