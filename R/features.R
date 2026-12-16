#' Feature maps of canobs orthomosaics
#'
#' Computes, for every orthomosaic, a map of features of a frozen vision model (DINOv2 ViT-S/14 by default, see
#' [cia_backbones()]): each patch of 14 x 14 pixels (16 x 16 for DINOv3) gets the vector of its token (384 values
#' with ViT-S), written as a GeoTIFF with one band per dimension, at 1/14 (1/16) of the resolution of the mosaic.
#' This is the heavy step of the analyses (a GPU is strongly advised). To build training data over series of
#' mosaics, [cia_extract()] keeps only the cells of tree crowns, without writing these large files.
#'
#' Three modes:
#' * `"v2"` (default): weighted mean of the overlapping tiles, inputs normalised as DINOv2 expects, nodata handled,
#'   same scale of values for every mosaic. Output `<mosaic>_feat_v2.tif`.
#' * `"legacy_norm"`: exact reproduction of `feature_maps_gen.py` of DL_pheno (H. Tulet), current version
#'   (2026-12-15), defects included (see the README): tiles normalised (ImageNet mean / std) before DINOv2. Same
#'   values (except a band along the east edge of the mosaic, < 518 px) as its version of 2026-11-26, on which the regression of H. Tulet was trained (`coefs = "HT"` of
#'   [cia_predict_deciduousness()]). Backbones `"dinov2_vits14"` (that of the regression), `"dinov2_vitb14"` or
#'   `"dinov2_vitl14"`. Output `<mosaic>_feat.tif`.
#' * `"legacy"`: the same code in its version of 2026-11-30, where the tiles went raw (0-255) to DINOv2: 383 of the
#'   384 bands are 0 after the min-max of the file. Kept only to reproduce maps made with that version.
#'
#' @param mosaics orthomosaics (.tif files) and/or folders of orthomosaics (output of canobsR). Files whose name
#'   contains "mask" are ignored; the date is read in the name (YYYYMMDD).
#' @param out_dir output folder.
#' @param mode `"v2"`, `"legacy_norm"` or `"legacy"`.
#' @param device `"auto"`, `"cuda"`, `"cpu"` (or `"cuda:1"`, `"mps"`).
#' @param backbone model, see [cia_backbones()]: `"dinov2_vits14"` (default, that of the article and of DL_pheno),
#'   `"dinov3_vits16"`, `"dinov3_vitl16_sat"`, `"dinov2_vitb14_reg4_plantnet"` (local weights), ...
#' @param stride pixels between two tiles, a multiple of the patch size (default of the backbone: 126 for DINOv2,
#'   128 for DINOv3; 130 in legacy).
#' @param tile_size pixels of the tiles given to the model, a multiple of the patch size (default of the backbone:
#'   518 for DINOv2, 512 for DINOv3).
#' @param resolution pixel size (m) at which the model sees the mosaics, resampled on the fly (average when
#'   coarser, bilinear when finer); NULL (default) = native resolution. Use it to give every site the same ground
#'   resolution (e.g. 0.05 for mosaics at 4.2 and 5 cm).
#' @param weights_dir folder of weights saved by [cia_download_weights()] (computers without internet); default
#'   the environment variable `CANOBSIA_WEIGHTS_DIR`, else download from Hugging Face.
#' @param batch_size tiles sent together to the GPU (lower it if the GPU runs out of memory).
#' @param dtype v2 only: `"int16"` (values x 500, scale factor written in the file; read in physical units by
#'   terra) or `"float32"` (twice larger).
#' @param precision v2 only: `"auto"` (default: `"fp16"` on a CUDA GPU, `"fp32"` otherwise), `"fp32"`, `"fp16"` or
#'   `"bf16"`. On the bench of Bouamir (RTX 2000 Ada), fp16 is 2.2 times faster than fp32, with features within 0.1
#'   of fp32 (values between -20 and +20, correlation 0.999998); bf16 is as fast but less precise (0.8).
#' @param weights local file of the weights of the backbone (required for `"dinov2_vitb14_reg4_plantnet"`); NULL to
#'   use `weights_dir` or to download them.
#' @param overwrite logical. Recomputes the maps that already exist.
#' @param pattern optional regular expression that the names of the mosaics must match.
#' @return A data.frame: mosaic, date, output, status ("done", "exists" or "error"), seconds, error.
#' @examples
#' \dontrun{
#' cia_setup()
#' res <- cia_features("D:/canobs/Bouamir/ORTHO_aligned", "D:/canobs/Bouamir/FEATURES")
#' f <- terra::rast(res$output[1])
#' }
#' @export
cia_features <- function(mosaics, out_dir, mode = c("v2", "legacy_norm", "legacy"), backbone = "dinov2_vits14", device = "auto",
                         stride = NULL, batch_size = 8, dtype = c("int16", "float32"), weights = NULL,
                         overwrite = FALSE, pattern = NULL, precision = c("auto", "fp32", "fp16", "bf16"),
                         tile_size = NULL, resolution = NULL, weights_dir = NULL) {
   mode <- match.arg(mode); dtype <- match.arg(dtype); precision <- match.arg(precision)
   mosaics <- normalizePath(mosaics, winslash = "/", mustWork = TRUE)
   dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
   out_dir <- normalizePath(out_dir, winslash = "/")
   if (!is.null(weights)) weights <- normalizePath(weights, winslash = "/", mustWork = TRUE)
   res <- .cia_call("features", "run", inputs = I(mosaics), out_dir = out_dir, mode = mode, device = device,
                    stride = stride, batch_size = as.integer(batch_size), dtype = dtype, weights = weights,
                    overwrite = overwrite, pattern = pattern, precision = precision, backbone = backbone,
                    tile_size = if (is.null(tile_size)) NULL else as.integer(tile_size), resolution = resolution,
                    weights_dir = weights_dir)
   df <- do.call(rbind, lapply(res, function(r) {
      data.frame(mosaic = r$mosaic, date = as.Date(if (is.null(r$date)) NA else r$date), output = r$output,
                 status = r$status, seconds = if (is.null(r$seconds)) NA_real_ else r$seconds,
                 error = if (is.null(r$error)) NA_character_ else r$error, stringsAsFactors = FALSE)
   }))
   n_err <- sum(df$status == "error")
   if (n_err) warning(n_err, " mosaic(s) failed: see the column `error`.", call. = FALSE)
   df
}
