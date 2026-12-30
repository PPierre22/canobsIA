# Tree crowns drawn by CanopyRS (canobsia.canopyrs), kept apart from the Python environment of canobsIA

.canopyrs_config_file <- function() file.path(.cia_config_dir(), "canopyrs.rds")

.canopyrs_dir <- function(dir = NULL) {
   if (!is.null(dir)) return(normalizePath(dir, winslash = "/", mustWork = FALSE))
   f <- .canopyrs_config_file()
   if (file.exists(f)) readRDS(f)$dir else NULL
}

#' Installs CanopyRS, for `cia_crowns_canopyrs()`
#'
#' Optional: only needed by [cia_crowns_canopyrs()]. Downloads the code of
#' [CanopyRS](https://github.com/hugobaudchon/CanopyRS) (fixed version), the few Python packages that it needs in
#' addition to those of canobsIA, and the weights of its two models, in one folder. The Python environment made by
#' [cia_setup()] is used but not modified, and nothing is compiled: deleting the folder removes everything.
#'
#' If the installation is interrupted, run the function again: it resumes. CanopyRS, detrex, detectron2, geodataset,
#' SAM 2 and the weights are distributed by their authors under the Apache 2.0 licence.
#'
#' @param dir folder of the installation (about 4 GB), empty or not created yet. Remembered for the next sessions.
#' @param weights_from optional folder that already holds the weights `dino_swinL_multi_NQOS.pth` and
#'   `sam2_hiera_large.pt` (e.g. copied from another computer), which are then not downloaded.
#' @return A list (invisibly): `dir`, `ready`.
#' @examples
#' \dontrun{
#' cia_canopyrs_setup("D:/canopyrs")
#' }
#' @export
cia_canopyrs_setup <- function(dir = NULL, weights_from = NULL) {
   dir <- .canopyrs_dir(dir)
   if (is.null(dir)) stop("Choose the folder of the installation (4 GB): cia_canopyrs_setup(\"D:/canopyrs\")", call. = FALSE)
   if (!is.null(weights_from)) weights_from <- normalizePath(weights_from, winslash = "/", mustWork = TRUE)
   res <- .cia_call("canopyrs", "install", dir = dir, weights_from = weights_from)
   if (!isTRUE(res$ready)) stop("The installation of CanopyRS is not complete: run cia_canopyrs_setup() again.", call. = FALSE)
   dir.create(.cia_config_dir(), recursive = TRUE, showWarnings = FALSE)
   saveRDS(list(dir = res$dir), .canopyrs_config_file())
   message("[OK] CanopyRS installed in ", res$dir)
   invisible(res[c("dir", "ready")])
}

#' Tree crowns of orthomosaics, drawn by CanopyRS
#'
#' Delineates the visible tree crowns of each RGB orthomosaic with the pretrained models of
#' [CanopyRS](https://github.com/hugobaudchon/CanopyRS): a detector (DINO, Swin-L) finds the crowns, SAM 2 draws
#' their outline. Each mosaic (date) is processed on its own. Install CanopyRS once with [cia_canopyrs_setup()].
#'
#' Needs an NVIDIA GPU with about 6.5 GB of free memory: nothing else can use an 8 GB GPU at the same time. About 3
#' minutes for 5 ha on a laptop GPU (RTX 2000 Ada). Not tested yet on a whole mosaic of an observatory: try first on
#' an area cut with [cia_crop_mosaic()]. The crowns are predictions: check them before using them as references.
#'
#' @param mosaics paths of RGB orthomosaics (`.tif`, projected CRS in metres).
#' @param out_dir output folder. A mosaic whose output is already there is not computed again.
#' @param score minimum score of the detector, between 0 and 1. Lower: more crowns, but more doubtful ones.
#' @param device "auto" (GPU if there is one), "cuda" or "cpu" (very slow).
#' @param dir folder of CanopyRS (default: the one of the last [cia_canopyrs_setup()]).
#' @param keep_work logical. Keeps the intermediate files (tiles, boxes, masks) in `out_dir/_work`.
#' @param overwrite logical. Computes again the mosaics already done.
#' @return A data.frame (invisibly), one row per mosaic: `mosaic`, `output`, `status`, `crowns`, `minutes`. Each output is
#'   a GeoPackage `<mosaic>_crowns.gpkg` with one polygon per crown: `crown_id`, `score_detector`, `score_segmenter`,
#'   `score` (geometric mean of both) and `area_m2`.
#' @examples
#' \dontrun{
#' r <- cia_crowns_canopyrs("D:/Mbalmayo/crop.tif", "D:/Mbalmayo/crowns")
#' crowns <- terra::vect(r$output)
#' }
#' @export
cia_crowns_canopyrs <- function(mosaics, out_dir, score = 0.3, device = c("auto", "cuda", "cpu"), dir = NULL,
                                keep_work = FALSE, overwrite = FALSE) {
   device <- match.arg(device)
   dir <- .canopyrs_dir(dir)
   if (is.null(dir)) stop("CanopyRS is not installed: run cia_canopyrs_setup() once.", call. = FALSE)
   mosaics <- normalizePath(mosaics, winslash = "/", mustWork = TRUE)
   out_dir <- normalizePath(out_dir, winslash = "/", mustWork = FALSE)
   res <- .cia_call("canopyrs", "crowns", mosaics = I(mosaics), out_dir = out_dir, dir = dir, score = score,
                    device = device, keep_work = keep_work, overwrite = overwrite)
   na <- function(x) if (is.null(x)) NA else x
   d <- do.call(rbind, lapply(res, function(r) as.data.frame(lapply(r, na), stringsAsFactors = FALSE)))
   bad <- grepl("^error", d$status)
   if (any(bad)) warning(sum(bad), " mosaic(s) failed, see the column status: ", paste(basename(d$mosaic[bad]), collapse = ", "),
                         call. = FALSE)
   invisible(d)
}
