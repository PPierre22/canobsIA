# Segmentation of tree crowns: CanopyRS (canobsia.canopyrs), kept apart from the Python environment of canobsIA

.canopyrs_config_file <- function() file.path(.cia_config_dir(), "canopyrs.rds")

.canopyrs_dir <- function(dir = NULL) {
   if (!is.null(dir)) return(normalizePath(dir, winslash = "/", mustWork = FALSE))
   f <- .canopyrs_config_file()
   if (file.exists(f)) readRDS(f)$dir else NULL
}

#' Installs CanopyRS, for `cia_crowns_segmentation()`
#'
#' Optional: only needed by [cia_crowns_segmentation()]. Downloads the code of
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

#' Segmentation of the tree crowns of orthomosaics
#'
#' Draws the outline of the visible tree crowns of each RGB orthomosaic, with a pretrained segmentation model: nothing to
#' train or to digitize. Each mosaic (date) is processed on its own and gives one GeoPackage, which can be used as
#' the crowns of [cia_pheno_crowns()]. With several dates of the same site, [cia_crowns_vote()] then keeps the crowns that
#' are found again from one date to the next. Tutorial: `vignette("Crowns-segmentation", "canobsIA")`.
#'
#' `model = "canopyrs"` (the only model for now) runs CanopyRS: a detector (DINO, Swin-L) finds the crowns, then SAM 2
#' draws their outline. Install it once with [cia_canopyrs_setup()].
#'
#' Needs an NVIDIA GPU with about 6.5 GB of free memory: nothing else can use an 8 GB GPU at the same time. About 3
#' minutes for 5 ha on a laptop GPU (RTX 2000 Ada). Not tested yet on a whole mosaic of an observatory: try first on
#' an area cut with [cia_crop_mosaic()]. Keep a margin of about 40 m around the area of interest, so that the crowns
#' of its edges are seen whole. The crowns are predictions: check them before using them as references.
#'
#' @section Credits:
#' The segmentation is the work of the authors of [CanopyRS](https://github.com/hugobaudchon/CanopyRS) (Hugo Baudchon,
#' Arthur Ouaknine, Martin Weiss, Mélisande Teng, Thomas R. Walla, Antoine Caron-Guay, Christopher Pal and Etienne
#' Laliberté), who wrote the pipeline and trained the detector. canobsIA only calls it: **please cite their paper when
#' you use this function** (see References). CanopyRS relies on detrex and detectron2 (DINO detector), SAM 2
#' (Meta) and geodataset. The code and the weights keep their Apache 2.0 licence.
#'
#' CanopyRS is made for Linux. canobsIA ported it to Windows: the compiled operation of the detector is replaced by an
#' equivalent in PyTorch and the worker processes by threads, when CanopyRS is loaded; its code and its weights are not
#' modified. On two areas of 220 m x 220 m (Bouamir, Mbalmayo), 96 to 97 % of the crowns of the original Linux version
#' are found again on Windows with nearly the same outline (IoU of 0.9 or more). Problems of this port should be
#' reported to canobsIA, not to the authors of CanopyRS.
#'
#' @references
#' Baudchon H., Ouaknine A., Weiss M., Teng M., Walla T. R., Caron-Guay A., Pal C., Laliberté E. (2026). SelvaBox: A
#' high-resolution dataset for tropical tree crown detection. *The Fourteenth International Conference on Learning
#' Representations*. <https://openreview.net/forum?id=GH7z1RURL6>
#'
#' @param mosaics paths of RGB orthomosaics (`.tif`, projected CRS in metres).
#' @param out_dir output folder. A mosaic whose output is already there is not computed again.
#' @param model segmentation model: "canopyrs".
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
#' r <- cia_crowns_segmentation("D:/Mbalmayo/crop.tif", "D:/Mbalmayo/canobs_results/segmentation/crowns")
#' crowns <- terra::vect(r$output)
#' }
#' @export
cia_crowns_segmentation <- function(mosaics, out_dir, model = "canopyrs", score = 0.3, device = c("auto", "cuda", "cpu"),
                                    dir = NULL, keep_work = FALSE, overwrite = FALSE) {
   model <- match.arg(model)
   device <- match.arg(device)
   dir <- .canopyrs_dir(dir)
   if (is.null(dir)) stop("CanopyRS is not installed: run cia_canopyrs_setup() once.", call. = FALSE)
   mosaics <- normalizePath(mosaics, winslash = "/", mustWork = TRUE)
   out_dir <- normalizePath(out_dir, winslash = "/", mustWork = FALSE)
   res <- .cia_call(model, "crowns", mosaics = I(mosaics), out_dir = out_dir, dir = dir, score = score,
                    device = device, keep_work = keep_work, overwrite = overwrite)
   na <- function(x) if (is.null(x)) NA else x
   d <- do.call(rbind, lapply(res, function(r) as.data.frame(lapply(r, na), stringsAsFactors = FALSE)))
   bad <- grepl("^error", d$status)
   if (any(bad)) warning(sum(bad), " mosaic(s) failed, see the column status: ", paste(basename(d$mosaic[bad]), collapse = ", "),
                         call. = FALSE)
   invisible(d)
}

#' Crowns found again at several dates (vote between dates)
#'
#' From the crowns drawn by [cia_crowns_segmentation()] on each mosaic of a site, makes one GeoPackage with the crowns that
#' are seen at several dates, each with the outline shared by most of these dates. The errors of one date (shadows,
#' blur, tree without leaves) are not repeated at the others, so they are voted out. About one minute for 12 dates of
#' 750 crowns, without GPU: when a date is added, run it again on all the files, only the new mosaic needs the segmentation.
#'
#' How the vote works:
#' 1. two outlines of different dates are the same crown if their IoU (shared area / total area) is at least `min_iou`;
#'    each date gives at most one vote to a crown;
#' 2. the crowns seen on at least `min_dates` dates are kept;
#' 3. the outline of a crown is the area covered by at least half of the dates that saw it (majority);
#' 4. where two crowns overlap, the one with more votes and better scores is kept whole; the other one loses the shared
#'    part, or is removed if this part is more than 30 % of it.
#'
#' The mosaics must be aligned with each other (aligned mosaics of canobsR) and cover the same area: a crown outside some
#' of the mosaics has fewer chances to be seen. A tree that fell keeps the votes of the earlier dates: the columns
#' `last_seen` and `seen_last` show the crowns to check, and `n_last` limits the vote to the recent dates.
#'
#' @param crowns the outputs of [cia_crowns_segmentation()] for **one** site: its data.frame, or the paths of the
#'   GeoPackages, or the folder that holds them (files `*_crowns.gpkg`). One file per date, with the date (`YYYYMMDD`) in
#'   its name, all made with the same `score`.
#' @param output GeoPackage to write (replaced if it exists).
#' @param min_dates minimum number of dates where a crown is seen. Default: one third of the dates, at least 2. Higher:
#'   fewer crowns, but surer ones; more than half of the dates is a strict majority.
#' @param min_iou minimum IoU between two outlines of the same crown, between 0 and 1.
#' @param n_last optional: uses only the `n_last` most recent dates.
#' @return A list (invisibly): `output`, `crowns` (number of crowns), `dates` used, `min_dates`, `seen_last` (number of
#'   crowns seen at the last date). The GeoPackage has one polygon per crown: `crown_id`, `n_dates` and `share` (number
#'   and share of the dates that saw it), `score` (mean), `first_seen`, `last_seen`, `seen_last` (1 if seen at the last
#'   date), `dates`, `area_m2`. `crown_id` is the rank in this file: it changes from one vote to another.
#' @seealso [cia_crowns_segmentation()]
#' @examples
#' \dontrun{
#' out <- "D:/Mbalmayo/canobs_results/segmentation"
#' mosaics <- cia_list_mosaics("D:/Mbalmayo/ORTHO_area")$path      # the same area at each date
#' s <- cia_crowns_segmentation(mosaics, file.path(out, "crowns"))
#' v <- cia_crowns_vote(s, file.path(out, "Mbalmayo_crowns_vote.gpkg"))
#' }
#' @export
cia_crowns_vote <- function(crowns, output, min_dates = NULL, min_iou = 0.5, n_last = NULL) {
   if (is.data.frame(crowns)) {
      bad <- grepl("^error", crowns$status)
      if (any(bad)) stop("The segmentation of ", sum(bad), " mosaic(s) failed: run cia_crowns_segmentation() again, or remove ",
                         "these rows to vote without them (", paste(basename(crowns$mosaic[bad]), collapse = ", "), ").",
                         call. = FALSE)
      crowns <- crowns$output
   } else if (length(crowns) == 1 && dir.exists(crowns)) {
      crowns <- list.files(crowns, "_crowns\\.gpkg$", full.names = TRUE)
      if (!length(crowns)) stop("No file *_crowns.gpkg in this folder.", call. = FALSE)
   }
   crowns <- normalizePath(crowns, winslash = "/", mustWork = TRUE)
   output <- normalizePath(output, winslash = "/", mustWork = FALSE)
   res <- .cia_call("crowns_vote", "vote", crowns = I(crowns), output = output, min_dates = min_dates, min_iou = min_iou,
                    n_last = n_last)
   res$dates <- as.Date(unlist(res$dates))
   invisible(res)
}
