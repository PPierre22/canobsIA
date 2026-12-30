#' Phenophase models stored in the package
#'
#' The trained models that [cia_pheno_crowns()], [cia_pheno_maps()] and [cia_pheno_crowns_from_maps()] apply.
#'
#' * `"tempcnn_couronne"`: one label per crown and date (L leafy, D leafless, F flush, DL partly leafless). For
#'   every image of a crown, a TempCNN reads the mean DINOv3 features and the mean colour (gcc, rcc, brightness)
#'   of the crown on that image, on the 2 images before and on the 2 images after (about +-1 month), and the
#'   number of days since the previous image. The date, the species, the site and the temperament are not inputs.
#' * `"tempcnn_pixel"`: the same window for every cell of the DINOv3 grid (16 x 16 pixels of the mosaic, 0.8 m at
#'   5 cm); probabilities of L, D and F. Used for the maps.
#'
#' @return A data.frame: model, scale ("couronne" or "pixel"), backbone, classes, F1_D, F1_F, F1_DL (spatial
#'   cross-validation on the reference labels), version.
#' @examples
#' \dontrun{
#' cia_models()
#' }
#' @export
cia_models <- function() {
   .rows_df(.cia_call("pheno", "available", .echo = FALSE),
            c("model", "scale", "backbone", "classes", "F1_D", "F1_F", "F1_DL", "version"))
}

#' Phenophase of tree crowns
#'
#' Predicts a label for every crown of `crowns` and every date of a series of orthomosaics: L (leafy), D
#' (leafless), F (flush) or DL (partly leafless, written "L/D" in the Excel file), with the probability of each
#' class.
#'
#' The model reads each image with the 2 images before and the 2 images after: the mosaics must be given as a
#' series, at least 5 dates per site, and their order is the order of the dates in their names (YYYYMMDD, as made
#' by canobsR, e.g. `20241015_Bouamir_ORTHO_aligned.tif`). A name without a date, or two mosaics of the same site
#' and date, stop the function. The site is read in the name too (the part after the date).
#'
#' The crowns only need their polygons and an identifier: the model uses neither the species, the site, nor the
#' date. The features of the cells of the crowns are first extracted from every mosaic with [cia_extract()]
#' (DINOv3, at 5 cm, as for the training): this is the long step, a GPU is strongly advised. It is kept in
#' `work_dir` and restarts where it stopped; run it again with more mosaics and only the new ones are computed.
#'
#' @param mosaics orthomosaics (.tif files) and/or folders.
#' @param crowns GeoPackage (or shapefile) of the crown polygons.
#' @param out_file output: `.xlsx` (one sheet per site, one row per crown, one column per date, as the files of
#'   reference labels, plus a sheet of the probabilities) or `.csv` (one row per crown and date).
#' @param model see [cia_models()].
#' @param id_col column of `crowns` identifying the crowns (default `crown_id`, else the row number).
#' @param keep_cols other columns of `crowns` copied to the output (species, ...).
#' @param work_dir folder of the extracted features (default: next to `out_file`).
#' @param layer layer of the GeoPackage, if several.
#' @param device `"auto"`, `"cuda"`, `"cpu"`.
#' @param batch_size tiles sent together to the GPU (lower it if the GPU runs out of memory).
#' @param weights,weights_dir local weights of DINOv3 (see [cia_download_weights()]).
#' @param pattern optional regular expression that the names of the mosaics must match.
#' @param cache_dir local folder where each mosaic is copied before being read (mosaics on a network server).
#' @param shard `"i/n"`: extract only the mosaics i, i + n, i + 2n, ... (first is 0; e.g. `"0/2"` and `"1/2"` on two
#'   GPUs or cluster nodes); then run again without `shard` to predict.
#' @param overwrite logical. Replaces `out_file`.
#' @return The table of the predictions (one row per crown and date), invisibly; the file is written.
#' @examples
#' \dontrun{
#' p <- cia_pheno_crowns("D:/canobs/Bouamir/ORTHO_aligned", "D:/canobs/crowns_Bouamir.gpkg",
#'                       "D:/canobs/Bouamir/pheno_couronnes.xlsx", id_col = "tree_id", keep_cols = "species")
#' }
#' @export
cia_pheno_crowns <- function(mosaics, crowns, out_file, model = "tempcnn_couronne", id_col = NULL, keep_cols = NULL,
                             work_dir = NULL, layer = NULL, device = "auto", batch_size = 8, weights = NULL,
                             weights_dir = NULL, pattern = NULL, cache_dir = NULL, shard = NULL, overwrite = FALSE) {
   out <- .pheno_out(out_file, overwrite)
   if (is.null(work_dir)) work_dir <- paste0(tools::file_path_sans_ext(out$file), "_features")
   res <- .cia_call("pheno", "crowns", mosaics = I(normalizePath(mosaics, winslash = "/", mustWork = TRUE)),
                    crowns = normalizePath(crowns, winslash = "/", mustWork = TRUE), out_file = out$csv,
                    model = model, work_dir = .dir(work_dir), id_col = id_col,
                    keep_cols = if (is.null(keep_cols)) NULL else I(keep_cols), layer = layer, device = device,
                    batch_size = as.integer(batch_size), weights = weights,
                    weights_dir = if (is.null(weights_dir)) NULL else normalizePath(weights_dir, winslash = "/"),
                    pattern = pattern, cache_dir = cache_dir, shard = shard, overwrite = TRUE)
   if (is.null(res$output)) { message(res$status); return(invisible(NULL)) }
   .pheno_finish(out, res)
}

#' Maps of phenophase probabilities
#'
#' Writes, for every mosaic of a series, a GeoTIFF of 3 bands: the probabilities of L (leafy), D (leafless) and F
#' (flush), x 254 in uint8 (255 = nodata), named `<mosaic>_pheno.tif`. The whole mosaic is covered: the features
#' are computed on overlapping tiles blended with Gaussian weights, so there is no gap and no seam between tiles.
#'
#' Resolution: one value per cell of the DINOv3 grid, i.e. 16 x 16 pixels of the mosaic (0.8 m at 5 cm), the
#' resolution of the information of the model. `fine = TRUE` gives a grid of half a cell (0.4 m) by computing the
#' features on 4 grids moved by half a cell: 4 times the computation time of the first pass, and maps 4 times
#' larger. The value of a fine cell still describes the 16 x 16 pixels around it.
#'
#' As for [cia_pheno_crowns()], the series needs at least 5 dates per site, ordered by the dates of the names, and
#' the mosaics of a site must share one pixel grid (ORTHO_aligned of canobsR).
#'
#' Two passes, each can be split over several GPUs or cluster nodes with `shard = "i/n"` and run alone with
#' `step`:
#' 1. `step = "cells"`: every mosaic alone (GPU): DINOv3, then the inputs of the model for every cell, kept in
#'    `work_dir` (about 6 times smaller than the 384 features).
#' 2. `step = "maps"`: the site by blocks of `block` x `block` cells: the series of every cell through the TempCNN,
#'    the probabilities of every date. The files of pass 1 are deleted at the end unless `keep_work = TRUE`.
#'
#' @param mosaics orthomosaics (.tif files) and/or folders.
#' @param out_dir output folder.
#' @param model a pixel model, see [cia_models()].
#' @param fine logical. Grid of half a cell (see above).
#' @param step `"all"`, `"cells"` or `"maps"`.
#' @param work_dir folder of the files of pass 1 (default `<out_dir>/_work`).
#' @param block cells per side of the blocks of pass 2 (memory: about block^2 x dates x 270 bytes).
#' @param keep_work logical. Keeps the files of pass 1.
#' @param dtype `"uint8"` (probability x 254, 255 = nodata) or `"float32"`.
#' @param shard `"i/n"` (first is 0: `"0/2"`, `"1/2"`): pass 1 takes the mosaics i, i + n, ..., pass 2 the sites
#'   i, i + n, ...
#' @param mask optional raster of the areas to leave out of the maps (river, rock, any non-forest area), of any
#'   grid, resolution or CRS: as in [terra::mask()], a cell of the maps is set to nodata where the mask, at the
#'   centre of the cell, equals one of `mask_value`, or is NA when `mask_value` is NULL. Masked cells are not
#'   computed. Used in pass 2: it can be changed and pass 2 run again alone (`step = "maps"`, `keep_work = TRUE`
#'   at the first run).
#' @param mask_value value(s) of `mask` to leave out (e.g. `1`), or NULL to leave out the NA cells of the mask.
#' @inheritParams cia_pheno_crowns
#' @return A list: pass1 and pass2 (data.frames of what was done), seconds, out_dir.
#' @examples
#' \dontrun{
#' m <- cia_pheno_maps("D:/canobs/Bouamir/ORTHO_aligned", "D:/canobs/Bouamir/canobs_results/phenology/maps")
#' # leave the river out (cells of value 1 of the mask)
#' m <- cia_pheno_maps("D:/canobs/Mbalmayo/ORTHO_aligned", "D:/canobs/Mbalmayo/canobs_results/phenology/maps",
#'                     mask = "D:/canobs/Mbalmayo/masque_fleuve.tif", mask_value = 1)
#' terra::plot(terra::rast(m$pass2$output[1]))
#' }
#' @export
cia_pheno_maps <- function(mosaics, out_dir, model = "tempcnn_pixel", fine = FALSE, step = c("all", "cells", "maps"),
                           work_dir = NULL, device = "auto", batch_size = 8, block = 128, keep_work = FALSE,
                           dtype = c("uint8", "float32"), shard = NULL, weights = NULL, weights_dir = NULL,
                           pattern = NULL, mask = NULL, mask_value = NULL, overwrite = FALSE) {
   step <- match.arg(step); dtype <- match.arg(dtype)
   if (fine) warning("fine = TRUE: DINOv3 runs 4 times per mosaic (4 times the computation time of the first ",
                     "pass) and the maps are 4 times larger; the information of a cell is still that of the 16 x 16 ",
                     "pixels around it.", call. = FALSE, immediate. = TRUE)
   res <- .cia_call("pheno", "maps", mosaics = I(normalizePath(mosaics, winslash = "/", mustWork = TRUE)),
                    out_dir = .dir(out_dir), model = model, work_dir = if (is.null(work_dir)) NULL else .dir(work_dir),
                    fine = fine, device = device, batch_size = as.integer(batch_size), weights = weights,
                    weights_dir = if (is.null(weights_dir)) NULL else normalizePath(weights_dir, winslash = "/"),
                    pattern = pattern, block = as.integer(block), keep_work = keep_work, dtype = dtype,
                    shard = shard, step = step, overwrite = overwrite,
                    mask = if (is.null(mask)) NULL else normalizePath(mask, winslash = "/", mustWork = TRUE),
                    mask_value = if (is.null(mask_value)) NULL else I(as.numeric(mask_value)))
   res$pass1 <- .rows_df(res$pass1, c("mosaic", "status", "seconds"))
   res$pass2 <- .rows_df(res$pass2, c("mosaic", "output", "status"))
   res
}

#' Phenophase of tree crowns from the maps
#'
#' Labels every crown on every map of [cia_pheno_maps()]: each cell whose centre is inside the crown gets a label
#' (L, D or F) by the thresholds of the pixel model, then the crown gets its label from the shares of D, F and L
#' cells, by a rule tuned on the reference labels, which also gives the class DL (partly leafless): F if enough F
#' cells; else DL if enough D and enough L cells; else D if enough D cells; else L.
#'
#' The labels are consistent with the maps and the crowns can be drawn after the maps were made, but they are a
#' little less reliable than those of [cia_pheno_crowns()], which reads the whole crown (cross-validation: same F1
#' for the flush, about 0.04 less for D and 0.2 less for DL).
#'
#' @param maps maps (`*_pheno.tif`) and/or folders of maps.
#' @inheritParams cia_pheno_crowns
#' @return The table of the predictions (one row per crown and date), invisibly; the file is written.
#' @export
cia_pheno_crowns_from_maps <- function(maps, crowns, out_file, model = "tempcnn_pixel", id_col = NULL,
                                       keep_cols = NULL, layer = NULL, overwrite = FALSE) {
   out <- .pheno_out(out_file, overwrite)
   res <- .cia_call("pheno", "crowns_from_maps", maps = I(normalizePath(maps, winslash = "/", mustWork = TRUE)),
                    crowns = normalizePath(crowns, winslash = "/", mustWork = TRUE), out_file = out$csv,
                    model = model, id_col = id_col, keep_cols = if (is.null(keep_cols)) NULL else I(keep_cols),
                    layer = layer, overwrite = TRUE)
   .pheno_finish(out, res)
}

# ── helpers ───────────────────────────────────────────────────────────────────────────────────────────────────────
.dir <- function(d) { dir.create(d, recursive = TRUE, showWarnings = FALSE); normalizePath(d, winslash = "/") }

.pheno_out <- function(out_file, overwrite) {
   ext <- tolower(tools::file_ext(out_file))
   if (!ext %in% c("xlsx", "csv")) stop("out_file must end in .xlsx or .csv", call. = FALSE)
   if (ext == "xlsx" && !requireNamespace("writexl", quietly = TRUE))
      stop("writing .xlsx needs the package writexl: install.packages(\"writexl\"), or give a .csv", call. = FALSE)
   if (file.exists(out_file) && !overwrite) stop(out_file, " exists (overwrite = TRUE to replace it)", call. = FALSE)
   dir.create(dirname(out_file), recursive = TRUE, showWarnings = FALSE)
   f <- file.path(normalizePath(dirname(out_file), winslash = "/"), basename(out_file))
   list(file = f, ext = ext, csv = if (ext == "csv") f else tempfile("cia_pheno_", fileext = ".csv"))
}

.pheno_finish <- function(out, res) {
   d <- utils::read.csv(out$csv, stringsAsFactors = FALSE, check.names = FALSE,
                        colClasses = stats::setNames("character", res$id_col))
   if (out$ext == "xlsx") {
      .pheno_excel(d, out$file, res$id_col, unlist(res$keep_cols), res$model)
      unlink(out$csv)
   }
   message(res$n_crowns, " crowns, ", res$n_rows, " crown x date, written to ", out$file)
   invisible(d)
}

# Excel like the files of reference labels: one sheet per site, one row per crown, one column per date
# (YYYY_MM_DD), cells "L;", "D;", "F;", "L/D;"; then a sheet of all the rows with the probabilities.
.pheno_excel <- function(d, file, id_col, keep_cols, model) {
   code <- c(L = "L;", D = "D;", F = "F;", DL = "L/D;")
   sheets <- list()
   for (s in sort(unique(d$site))) {
      x <- d[d$site == s, ]
      dates <- sort(unique(x$date))
      ids <- unique(x[[id_col]])
      w <- data.frame(site = s, id = ids, stringsAsFactors = FALSE, check.names = FALSE)
      names(w)[2] <- id_col
      for (k in keep_cols) w[[k]] <- x[[k]][match(ids, x[[id_col]])]
      w$n <- as.integer(table(factor(x[[id_col]], levels = ids)))
      for (dt in dates) {
         xi <- x[x$date == dt, ]
         w[[gsub("-", "_", dt)]] <- unname(code[xi$label[match(ids, xi[[id_col]])]])
      }
      o <- suppressWarnings(as.numeric(w[[id_col]]))
      sheets[[if (nzchar(s)) s else "site"]] <- w[order(if (all(!is.na(o))) o else w[[id_col]]), ]
   }
   sheets[["probabilites"]] <- d
   sheets[["lisez-moi"]] <- data.frame(element = c("modele", "labels", "probabilites", "n", "paquet", "date"),
      description = c(model, "L; feuille, D; defeuille, F; flush, L/D; partiellement defeuille (vide = pas d'image)",
                      "feuille probabilites : P_L, P_D, P_F (et P_DL) par couronne et date",
                      "nombre d'images de la couronne", paste("canobsIA", tryCatch(as.character(utils::packageVersion("canobsIA")), error = function(e) "dev")),
                      format(Sys.Date())))
   writexl::write_xlsx(sheets, file)
}
