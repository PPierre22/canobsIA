#' Vision models available for the feature maps
#'
#' @return A data.frame: backbone (name to give to `backbone =`), timm_name, patch_size (pixels of a token),
#'   tile_size and stride (defaults, pixels), embed_dim (number of features), weights (`"hub"`: downloaded from
#'   Hugging Face at first use; `"local file"`: to give with `weights =`), licence, description.
#' @examples
#' \dontrun{
#' cia_backbones()
#' }
#' @export
cia_backbones <- function() {
   res <- .cia_call("backbones", "table")
   do.call(rbind, lapply(res, function(r) as.data.frame(r, stringsAsFactors = FALSE)))
}

#' Saves the weights of backbones for computers without internet access
#'
#' Downloads the public weights of `backbones` (Hugging Face, through timm) and saves them in `out_dir` as
#' `<backbone>.safetensors`. On the computer without internet (e.g. the nodes of a GPU cluster), copy the folder and
#' give it as `weights_dir =` to [cia_features()] / [cia_extract()], or set the environment variable
#' `CANOBSIA_WEIGHTS_DIR`. The weights of `"dinov2_vitb14_reg4_plantnet"` are not on Hugging Face: give the file of
#' Pl@ntNet with `weights =`.
#'
#' @param backbones names, see [cia_backbones()].
#' @param out_dir output folder.
#' @return A data.frame: backbone, status, file, sha256 (fingerprint of the weights, recorded in every output).
#' @export
cia_download_weights <- function(backbones = "dinov2_vits14", out_dir) {
   dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
   out_dir <- normalizePath(out_dir, winslash = "/")
   res <- .cia_call("backbones", "export", names = I(backbones), out_dir = out_dir)
   do.call(rbind, lapply(res, function(r) {
      data.frame(backbone = r$backbone, status = r$status, file = if (is.null(r$file)) NA_character_ else r$file,
                 sha256 = if (is.null(r$sha256)) NA_character_ else r$sha256, stringsAsFactors = FALSE)
   }))
}

#' Features of fixed pixels of tree crowns over series of orthomosaics (training data)
#'
#' For every orthomosaic of `mosaics`, computes the feature map of every backbone of `backbones` (as
#' [cia_features()], mode v2) and writes the features of the cells that contain the points of `crowns` (usually the
#' fixed pixels drawn by [cia_sample_pixels()]) to a Parquet file per mosaic and backbone: one row per point and
#' date, with `<id_col>, <keep_cols>, date, mosaic, row, col, x, y, dist_edge, R, G, B, valid_frac, f000, f001, ...`.
#' The feature maps themselves are not written (unless `keep_features = TRUE`).
#'
#' * `R, G, B`: mean colour of the pixels of the cell, `valid_frac`: part of its pixels with data. They are there
#'   to filter shadows, gaps and the edges of the mosaics afterwards.
#' * `crowns` can also be polygons: every cell whose centre lies inside is written, with `dist_edge` (distance to
#'   the edge of the polygon).
#' * Each mosaic is read once for all the backbones; with `cache_dir` it is first copied to a local disk.
#' * Restart: run the same call again after an interruption (crash, end of a SLURM job): the mosaics already done
#'   are skipped. The parameters of the run are saved in `<out_dir>/<backbone>/run.json` and checked at every
#'   restart: a call with other parameters (stride, precision, weights, crowns, ...) is refused, so that a run never
#'   mixes incomparable data.
#' * Traceability: `run.json`, `status/<mosaic>.json` (times, counts, machine, versions, metadata CANOBS_* of the
#'   mosaic) and `log.txt`; the parameters are also in the metadata of every Parquet file.
#' * Several machines or SLURM jobs can share `out_dir` with `shard = "i/n"` (the same can be run without R:
#'   `python -m canobsia extract ...`).
#'
#' @param mosaics orthomosaics (.tif files) and/or folders of orthomosaics (date read in the names, YYYYMMDD).
#' @param crowns GeoPackage (or shapefile) of crown polygons, or of points; any CRS (reprojected).
#' @param out_dir output folder (one subfolder per backbone).
#' @param backbones one or several backbones, see [cia_backbones()].
#' @param id_col column of `crowns` identifying the points or crowns (unique values), e.g. `"point_id"` for the
#'   points of [cia_sample_pixels()]; default `crown_id` if present, else the row number.
#' @param keep_cols other columns of `crowns` copied to the output (e.g. `c("crown_id", "species")` for the points
#'   of [cia_sample_pixels()]).
#' @param layer layer of the GeoPackage (default: the first one).
#' @param cache_dir local folder where each mosaic is copied before being read, then deleted (mosaics on a network
#'   server such as WORK: one copy per mosaic for all the backbones, instead of reading through the network); NULL
#'   reads the mosaics where they are.
#' @param weights NULL, a file (one backbone) or a named list `list(backbone = file)`.
#' @param weights_dir folder of weights saved by [cia_download_weights()].
#' @param stride,tile_size,resolution,precision,dtype,batch_size,device see [cia_features()].
#' @param min_dist_edge only the cells at least this far (m) from the edge of their crown are written: less data,
#'   but the inner buffer can no longer be made smaller afterwards. Default 0: every cell (the buffer is then chosen
#'   in [cia_read_crowns()]).
#' @param keep_features logical. Also writes the feature maps (GeoTIFF) in `<out_dir>/<backbone>/features`.
#' @param pattern optional regular expression that the names of the mosaics must match.
#' @param shard `"i/n"`: this call only takes the mosaics i, i + n, i + 2n, ... (first is 0), for parallel jobs.
#' @param overwrite logical. Recomputes the mosaics already done.
#' @param extra other sets of points read from the same feature maps (no second computation), each written in its
#'   own folder with the same layout: a list of lists `list(crowns = file, out_dir = dir, id_col = ..., keep_cols =
#'   c(...), dates = c("2023-01-05", ...))`. `dates` (optional) limits the set to the mosaics of these dates. A
#'   mosaic already done for `crowns` but not for an extra set is computed again for that set only.
#' @return A data.frame: backbone, mosaic, date, status ("done", "exists", "error"), seconds, n_crowns (number of
#'   distinct `id_col` written: points or crowns), n_cells (rows written), parquet_mb, output, error.
#' @examples
#' \dontrun{
#' res <- cia_extract(c("D:/canobs/Mbalmayo/ORTHO_aligned", "D:/canobs/Bouamir/ORTHO_aligned"),
#'                    crowns = "D:/canobs/crowns_Mbalmayo_Bouamir.gpkg", id_col = "tree_id",
#'                    out_dir = "D:/canobsIA/training", backbones = c("dinov2_vits14", "dinov3_vits16"))
#' d <- cia_read_crowns("D:/canobsIA/training/dinov2_vits14", min_dist_edge = 2)
#' }
#' @export
cia_extract <- function(mosaics, crowns, out_dir, backbones = "dinov2_vits14", id_col = NULL, keep_cols = NULL,
                        layer = NULL, cache_dir = NULL,
                        weights = NULL, weights_dir = NULL, stride = NULL, tile_size = NULL, resolution = NULL,
                        precision = c("auto", "fp32", "fp16", "bf16"), dtype = c("int16", "float32"),
                        batch_size = 8, device = "auto", keep_features = FALSE, pattern = NULL, shard = NULL,
                        overwrite = FALSE, min_dist_edge = 0, extra = NULL) {
   precision <- match.arg(precision); dtype <- match.arg(dtype)
   mosaics <- normalizePath(mosaics, winslash = "/", mustWork = TRUE)
   crowns <- normalizePath(crowns, winslash = "/", mustWork = TRUE)
   dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
   out_dir <- normalizePath(out_dir, winslash = "/")
   if (is.list(weights)) weights <- lapply(weights, normalizePath, winslash = "/", mustWork = TRUE)
   else if (!is.null(weights)) weights <- normalizePath(weights, winslash = "/", mustWork = TRUE)
   if (!is.null(weights_dir)) weights_dir <- normalizePath(weights_dir, winslash = "/", mustWork = TRUE)
   int <- function(x) if (is.null(x)) NULL else as.integer(x)
   if (!is.null(extra)) {
     if (!is.null(extra$crowns)) extra <- list(extra)          # a single set given without list()
     extra <- lapply(extra, function(e) {
       e$crowns <- normalizePath(e$crowns, winslash = "/", mustWork = TRUE)
       dir.create(e$out_dir, recursive = TRUE, showWarnings = FALSE)
       e$out_dir <- normalizePath(e$out_dir, winslash = "/")
       if (!is.null(e$keep_cols)) e$keep_cols <- I(e$keep_cols)
       if (!is.null(e$dates)) e$dates <- I(as.character(e$dates))
       e
     })
   }
   res <- .cia_call("extract", "run", mosaics = I(mosaics), crowns = crowns, out_dir = out_dir,
                    backbones = I(backbones), id_col = id_col, layer = layer, weights = weights,
                    keep_cols = if (is.null(keep_cols)) NULL else I(keep_cols), cache_dir = cache_dir,
                    weights_dir = weights_dir, stride = int(stride), tile_size = int(tile_size),
                    resolution = resolution, precision = precision, dtype = dtype, batch_size = int(batch_size),
                    device = device, keep_features = keep_features, pattern = pattern, shard = shard,
                    overwrite = overwrite, min_dist_edge = min_dist_edge, extra = extra)
   df <- .rows_df(res, c("backbone", "mosaic", "date", "status", "seconds", "n_crowns", "n_cells", "parquet_mb",
                         "output", "error", "point_set"))
   n_err <- sum(df$status == "error")
   if (n_err) warning(n_err, " mosaic(s) failed: see the column `error` and log.txt.", call. = FALSE)
   df
}

#' State of the extraction runs of a folder
#'
#' @param out_dir the `out_dir` of [cia_extract()].
#' @return A data.frame, one row per backbone and mosaic: status, seconds, n_crowns, n_cells, parquet_mb, error,
#'   host, finished.
#' @export
cia_extract_status <- function(out_dir) {
   out_dir <- normalizePath(out_dir, winslash = "/", mustWork = TRUE)
   .rows_df(.cia_call("extract", "summary", out_dir = out_dir),
            c("backbone", "date", "mosaic", "status", "seconds", "n_crowns", "n_cells", "parquet_mb", "error",
              "host", "finished"))
}

#' Reads the features of crowns written by cia_extract()
#'
#' Needs the R package arrow. Features stored in int16 are converted to their values (x scale of the metadata).
#'
#' @param path a Parquet file, or the folder of a backbone (`<out_dir>/<backbone>`) or its subfolder `crowns`.
#' @param min_dist_edge keep the cells at least this far (m) from the edge of their crown (2 in the article);
#'   0 keeps all. Points (NaN) are always kept.
#' @param dates optional vector of dates (Date or "YYYY-MM-DD") to read.
#' @return A data.frame (one row per cell, crown and date), with the parameters of the run in attribute "canobsia".
#' @export
cia_read_crowns <- function(path, min_dist_edge = 0, dates = NULL) {
   if (!requireNamespace("arrow", quietly = TRUE)) stop("cia_read_crowns() needs the package arrow: install.packages('arrow')",
                                                       call. = FALSE)
   if (dir.exists(file.path(path, "crowns"))) path <- file.path(path, "crowns")
   files <- if (dir.exists(path)) list.files(path, "\\.parquet$", full.names = TRUE) else path
   if (!length(files)) stop("no Parquet file in ", path, call. = FALSE)
   meta <- list()
   out <- lapply(files, function(f) {
      t <- arrow::read_parquet(f, as_data_frame = FALSE)
      if (is.null(meta$dtype)) meta <<- jsonlite::fromJSON(t$schema$metadata$canobsia)
      d <- as.data.frame(t)
      d$date <- as.character(d$date)
      if (!is.null(dates)) d <- d[d$date %in% as.character(as.Date(dates)), , drop = FALSE]
      if (min_dist_edge > 0) d <- d[is.na(d$dist_edge) | d$dist_edge >= min_dist_edge, , drop = FALSE]
      d$mosaic <- as.character(d$mosaic)
      d
   })
   df <- do.call(rbind, out)
   fc <- grep("^f[0-9]{3,}$", names(df), value = TRUE)
   if (identical(meta$dtype, "int16")) df[fc] <- lapply(df[fc], function(v) as.numeric(v) * meta$int16_scale)
   df$date <- as.Date(df$date)
   rownames(df) <- NULL
   attr(df, "canobsia") <- meta
   df
}

#' Compares feature configurations before a large computation
#'
#' On two overlapping crops of `mosaic`, computes the features with several configurations (backbone, stride, tile
#' size, resolution) and reports, for each one: time (extrapolated to the whole mosaic on this computer), periodic
#' pattern at the stride of the tiles, agreement of the two crops on the same ground, size of the data. Writes
#' `rapport_configurations.md` (in French), `results_configurations.json` and PCA images in `out_dir`.
#'
#' @param mosaic path of an orthomosaic.
#' @param out_dir output folder.
#' @param configs list of configurations, each a list with `backbone` and optionally `stride`, `tile_size`,
#'   `resolution`; NULL for the default comparison (DINOv2 ViT-S/14 at strides 126, 98 and 70; DINOv2 with
#'   registers; DINOv2 ViT-B/14; DINOv3 ViT-S/16; DINOv3 ViT-L/16 satellite).
#' @param weights named list `list(backbone = file)` for backbones without public weights (PlantNet).
#' @param size side of the crops, in pixels.
#' @param device,precision see [cia_features()].
#' @return The path of the report (invisibly).
#' @examples
#' \dontrun{
#' cia_compare("C:/R_projects/canobsIA_data/20260105_Bouamir_ORTHO_aligned_local.tif",
#'             "C:/R_projects/canobsIA_data/configurations")
#' }
#' @export
cia_compare <- function(mosaic, out_dir, configs = NULL, weights = NULL, size = 5000, device = "auto",
                        precision = "auto") {
   mosaic <- normalizePath(mosaic, winslash = "/", mustWork = TRUE)
   dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
   out_dir <- normalizePath(out_dir, winslash = "/")
   if (!is.null(configs)) configs <- lapply(configs, function(c) lapply(c, function(v) if (is.numeric(v) && v == round(v) && v > 1) as.integer(v) else v))
   if (!is.null(weights)) weights <- lapply(weights, normalizePath, winslash = "/", mustWork = TRUE)
   res <- .cia_call("bench", "compare", mosaic = mosaic, out_dir = out_dir, configs = configs, weights = weights,
                    size = as.integer(size), device = device, precision = precision)
   message("[OK] report: ", res$report)
   invisible(res$report)
}

# list of records (lists) -> data.frame with the given columns (NULL -> NA)
.rows_df <- function(res, cols) {
   if (!length(res)) return(as.data.frame(setNames(replicate(length(cols), character(0), simplify = FALSE), cols)))
   df <- do.call(rbind, lapply(res, function(r) {
      as.data.frame(setNames(lapply(cols, function(k) { v <- r[[k]]; if (is.null(v) || is.list(v)) NA else v }),
                             cols), stringsAsFactors = FALSE)
   }))
   if ("date" %in% cols) df$date <- as.Date(df$date)
   df
}
