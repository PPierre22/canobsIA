# Feature maps of canobs orthomosaics

Computes, for every orthomosaic, a map of features of a frozen vision
model (DINOv2 ViT-S/14 by default, see
[`cia_backbones()`](https://ppierre22.github.io/canobsIA/reference/cia_backbones.md)):
each patch of 14 x 14 pixels (16 x 16 for DINOv3) gets the vector of its
token (384 values with ViT-S), written as a GeoTIFF with one band per
dimension, at 1/14 (1/16) of the resolution of the mosaic. This is the
heavy step of the analyses (a GPU is strongly advised). To build
training data over series of mosaics,
[`cia_extract()`](https://ppierre22.github.io/canobsIA/reference/cia_extract.md)
keeps only the cells of tree crowns, without writing these large files.

## Usage

``` r
cia_features(
  mosaics,
  out_dir,
  mode = c("v2", "legacy_norm", "legacy"),
  backbone = "dinov2_vits14",
  device = "auto",
  stride = NULL,
  batch_size = 8,
  dtype = c("int16", "float32"),
  weights = NULL,
  overwrite = FALSE,
  pattern = NULL,
  precision = c("auto", "fp32", "fp16", "bf16"),
  tile_size = NULL,
  resolution = NULL,
  weights_dir = NULL
)
```

## Arguments

- mosaics:

  orthomosaics (.tif files) and/or folders of orthomosaics (output of
  canobsR). Files whose name contains "mask" are ignored; the date is
  read in the name (YYYYMMDD).

- out_dir:

  output folder.

- mode:

  `"v2"`, `"legacy_norm"` or `"legacy"`.

- backbone:

  model, see
  [`cia_backbones()`](https://ppierre22.github.io/canobsIA/reference/cia_backbones.md):
  `"dinov2_vits14"` (default, that of the article and of DL_pheno),
  `"dinov3_vits16"`, `"dinov3_vitl16_sat"`,
  `"dinov2_vitb14_reg4_plantnet"` (local weights), ...

- device:

  `"auto"`, `"cuda"`, `"cpu"` (or `"cuda:1"`, `"mps"`).

- stride:

  pixels between two tiles, a multiple of the patch size (default of the
  backbone: 126 for DINOv2, 128 for DINOv3; 130 in legacy).

- batch_size:

  tiles sent together to the GPU (lower it if the GPU runs out of
  memory).

- dtype:

  v2 only: `"int16"` (values x 500, scale factor written in the file;
  read in physical units by terra) or `"float32"` (twice larger).

- weights:

  local file of the weights of the backbone (required for
  `"dinov2_vitb14_reg4_plantnet"`); NULL to use `weights_dir` or to
  download them.

- overwrite:

  logical. Recomputes the maps that already exist.

- pattern:

  optional regular expression that the names of the mosaics must match.

- precision:

  v2 only: `"auto"` (default: `"fp16"` on a CUDA GPU, `"fp32"`
  otherwise), `"fp32"`, `"fp16"` or `"bf16"`. On the bench of Bouamir
  (RTX 2000 Ada), fp16 is 2.2 times faster than fp32, with features
  within 0.1 of fp32 (values between -20 and +20, correlation 0.999998);
  bf16 is as fast but less precise (0.8).

- tile_size:

  pixels of the tiles given to the model, a multiple of the patch size
  (default of the backbone: 518 for DINOv2, 512 for DINOv3).

- resolution:

  pixel size (m) at which the model sees the mosaics, resampled on the
  fly (average when coarser, bilinear when finer); NULL (default) =
  native resolution. Use it to give every site the same ground
  resolution (e.g. 0.05 for mosaics at 4.2 and 5 cm).

- weights_dir:

  folder of weights saved by
  [`cia_download_weights()`](https://ppierre22.github.io/canobsIA/reference/cia_download_weights.md)
  (computers without internet); default the environment variable
  `CANOBSIA_WEIGHTS_DIR`, else download from Hugging Face.

## Value

A data.frame: mosaic, date, output, status ("done", "exists" or
"error"), seconds, error.

## Details

Three modes:

- `"v2"` (default): weighted mean of the overlapping tiles, inputs
  normalised as DINOv2 expects, nodata handled, same scale of values for
  every mosaic. Output `<mosaic>_feat_v2.tif`.

- `"legacy_norm"`: exact reproduction of `feature_maps_gen.py` of
  DL_pheno (H. Tulet), current version (2026-12-15), defects included
  (see the README): tiles normalised (ImageNet mean / std) before
  DINOv2. Same values (except a band along the east edge of the mosaic,
  \< 518 px) as its version of 2026-11-26, on which the regression of H.
  Tulet was trained (`coefs = "HT"` of
  [`cia_predict_deciduousness()`](https://ppierre22.github.io/canobsIA/reference/cia_predict_deciduousness.md)).
  Backbones `"dinov2_vits14"` (that of the regression),
  `"dinov2_vitb14"` or `"dinov2_vitl14"`. Output `<mosaic>_feat.tif`.

- `"legacy"`: the same code in its version of 2026-11-30, where the
  tiles went raw (0-255) to DINOv2: 383 of the 384 bands are 0 after the
  min-max of the file. Kept only to reproduce maps made with that
  version.

## Examples

``` r
if (FALSE) { # \dontrun{
cia_setup()
res <- cia_features("D:/canobs/Bouamir/ORTHO_aligned", "D:/canobs/Bouamir/FEATURES")
f <- terra::rast(res$output[1])
} # }
```
