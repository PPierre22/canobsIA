#' Feature maps of canobs orthomosaics
#'
#' Computes, for every orthomosaic, a map of DINOv2 features: each patch of 14 x 14 pixels gets the vector of its
#' token (384 values with ViT-S/14), written as a GeoTIFF with one band per dimension, at 1/14 of the resolution of
#' the mosaic. This is the heavy step of the analyses (a GPU is strongly advised).
#'
#' Two modes:
#' * `"v2"` (default): weighted mean of the overlapping tiles, inputs normalised as DINOv2 expects, nodata handled,
#'   same scale of values for every mosaic. Output `<mosaic>_feat_v2.tif`.
#' * `"legacy"`: exact reproduction of `feature_maps_gen.py` of DL_pheno (H. Tulet), on which the current
#'   deciduousness regression was trained, defects included (see the README). Output `<mosaic>_feat.tif`.
#'
#' @param mosaics orthomosaics (.tif files) and/or folders of orthomosaics (output of canobsR). Files whose name
#'   contains "mask" are ignored; the date is read in the name (YYYYMMDD).
#' @param out_dir output folder.
#' @param mode `"v2"` or `"legacy"`.
#' @param device `"auto"`, `"cuda"`, `"cpu"` (or `"cuda:1"`, `"mps"`).
#' @param stride pixels between two tiles of 518 px (default 126 in v2, a multiple of 14; 130 in legacy).
#' @param batch_size tiles sent together to the GPU (lower it if the GPU runs out of memory).
#' @param dtype v2 only: `"int16"` (values x 500, scale factor written in the file; read in physical units by
#'   terra) or `"float32"` (twice larger).
#' @param precision v2 only: `"auto"` (default: `"fp16"` on a CUDA GPU, `"fp32"` otherwise), `"fp32"`, `"fp16"` or
#'   `"bf16"`. On the bench of Bouamir (RTX 2000 Ada), fp16 is 2.2 times faster than fp32, with features within 0.1
#'   of fp32 (values between -20 and +20, correlation 0.999998); bf16 is as fast but less precise (0.8).
#' @param weights local file of the DINOv2 weights (computers without internet access); NULL to download them.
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
cia_features <- function(mosaics, out_dir, mode = c("v2", "legacy"), device = "auto", stride = NULL,
                         batch_size = 8, dtype = c("int16", "float32"), weights = NULL, overwrite = FALSE,
                         pattern = NULL, precision = c("auto", "fp32", "fp16", "bf16")) {
   mode <- match.arg(mode); dtype <- match.arg(dtype); precision <- match.arg(precision)
   mosaics <- normalizePath(mosaics, winslash = "/", mustWork = TRUE)
   dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
   out_dir <- normalizePath(out_dir, winslash = "/")
   if (!is.null(weights)) weights <- normalizePath(weights, winslash = "/", mustWork = TRUE)
   res <- .cia_call("features", "run", inputs = I(mosaics), out_dir = out_dir, mode = mode, device = device,
                    stride = stride, batch_size = as.integer(batch_size), dtype = dtype, weights = weights,
                    overwrite = overwrite, pattern = pattern, precision = precision)
   df <- do.call(rbind, lapply(res, function(r) {
      data.frame(mosaic = r$mosaic, date = as.Date(if (is.null(r$date)) NA else r$date), output = r$output,
                 status = r$status, seconds = if (is.null(r$seconds)) NA_real_ else r$seconds,
                 error = if (is.null(r$error)) NA_character_ else r$error, stringsAsFactors = FALSE)
   }))
   n_err <- sum(df$status == "error")
   if (n_err) warning(n_err, " mosaic(s) failed: see the column `error`.", call. = FALSE)
   df
}
