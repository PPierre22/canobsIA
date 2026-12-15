#' Crop of a small area of an orthomosaic, for tests
#'
#' Writes a square crop of an orthomosaic (same bands, type, CRS, resolution and nodata), to try the analyses
#' quickly on a small area before running them on whole mosaics (a canobs mosaic is often 50 000 px wide or more).
#' The name of the crop keeps the date of the mosaic at its start, so that [cia_features()] reads it.
#'
#' @param mosaic path of the orthomosaic (.tif).
#' @param out_file path of the crop; by default `<mosaic>_crop<size>.tif`, next to the mosaic.
#' @param size side of the crop, in pixels (5000 px = 250 m at 5 cm).
#' @param x,y centre of the crop, in the coordinates (CRS) of the mosaic; by default the centre of the mosaic.
#' @param overwrite logical. Replaces an existing crop.
#' @return A list: `output` (path of the crop), `width`, `height`, `col_off`, `row_off` (position in the mosaic,
#'   pixels) and `valid_fraction` (part of the crop inside the mosaic, i.e. not nodata).
#' @examples
#' \dontrun{
#' crop <- cia_crop_mosaic("C:/R_projects/canobsIA_data/20260105_Bouamir_ORTHO_aligned_local.tif")
#' cia_features(crop$output, "C:/R_projects/canobsIA_data/features")
#' }
#' @export
cia_crop_mosaic <- function(mosaic, out_file = NULL, size = 5000, x = NULL, y = NULL, overwrite = FALSE) {
   mosaic <- normalizePath(mosaic, winslash = "/", mustWork = TRUE)
   if (!is.null(out_file)) out_file <- normalizePath(out_file, winslash = "/", mustWork = FALSE)
   if (xor(is.null(x), is.null(y))) stop("Give both x and y, or neither.", call. = FALSE)
   .cia_call("mosaics", "crop", mosaic = mosaic, out_file = out_file, size = as.integer(size), x = x, y = y,
             overwrite = overwrite)
}

#' List the orthomosaics of one or several folders
#'
#' Reads only the headers of the files (fast, also on a network server such as WORK): nothing is copied. Use the
#' result to choose the mosaics to process (dates, sites), then give the column `path` (or a subset of it) to
#' [cia_extract()].
#'
#' @param paths folders and/or files (.tif). Files whose name contains "mask" are ignored.
#' @param pattern optional regular expression that the names must match (e.g. `"ORTHO_aligned"`).
#' @param from,to optional first / last date (Date or "YYYY-MM-DD"), inclusive.
#' @return A data.frame, one row per mosaic sorted by date: path, name, date, width, height, bands, res_m, crs,
#'   xmin, ymax, nodata, gb (size in GB), grid_dx, grid_dy (position of the origin in the pixel grid: identical for
#'   all the dates of a site when its mosaics share one pixel grid), error.
#' @examples
#' \dontrun{
#' m <- cia_list_mosaics("//server/WORK/canobs/Bouamir/ORTHO_aligned", from = "2024-01-01")
#' table(format(m$date, "%Y"))
#' }
#' @export
cia_list_mosaics <- function(paths, pattern = NULL, from = NULL, to = NULL) {
   paths <- normalizePath(paths, winslash = "/", mustWork = TRUE)
   d <- function(x) if (is.null(x)) NULL else as.character(as.Date(x))
   res <- .cia_call("mosaics", "describe", inputs = I(paths), pattern = pattern, date_from = d(from), date_to = d(to),
                    .echo = FALSE)
   .rows_df(res, c("path", "name", "date", "width", "height", "bands", "res_m", "crs", "xmin", "ymax", "nodata",
                   "gb", "grid_dx", "grid_dy", "error"))
}
