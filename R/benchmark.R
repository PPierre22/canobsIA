#' Test bench of the feature maps on a real orthomosaic
#'
#' Runs, in one go (15-45 min on a laptop GPU), on two overlapping crops of `mosaic`:
#' 1. speed: reading of the mosaic and computation for several batch sizes and precisions (fp32, fp16, bf16), with
#'    the GPU memory used and the extrapolation to the whole mosaic;
#' 2. checks, in real conditions, of the defects of the original code of DL_pheno (mode `"legacy"`) against the
#'    mode `"v2"`: grid pattern, position of the features (shift to the north), comparability of the values between
#'    two files that overlap, effect of the normalisation of the inputs.
#'
#' Writes `rapport_benchmark.md` (in French), `results.json` and images (PCA of the features) in `out_dir`.
#'
#' @param mosaic path of an orthomosaic.
#' @param out_dir output folder.
#' @param size side of the crops, in pixels.
#' @param device `"auto"`, `"cuda"` or `"cpu"`.
#' @param weights local file of the DINOv2 weights, or NULL to download them.
#' @return The path of the report (invisibly).
#' @examples
#' \dontrun{
#' cia_benchmark("C:/R_projects/canobsIA_data/20260105_Bouamir_ORTHO_aligned_local.tif",
#'               "C:/R_projects/canobsIA_data/benchmark")
#' }
#' @export
cia_benchmark <- function(mosaic, out_dir, size = 5000, device = "auto", weights = NULL) {
   mosaic <- normalizePath(mosaic, winslash = "/", mustWork = TRUE)
   dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
   out_dir <- normalizePath(out_dir, winslash = "/")
   res <- .cia_call("bench", "run", mosaic = mosaic, out_dir = out_dir, size = as.integer(size), device = device,
                    weights = weights)
   message("[OK] report: ", res$report, " (", round(res$seconds / 60), " min)")
   invisible(res$report)
}
