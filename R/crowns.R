#' Attribute table of the crowns
#'
#' Reads the attributes of a GeoPackage (or shapefile) of crowns, without the geometries, and adds their area, to
#' choose and stratify the crowns in R before drawing the pixels ([cia_stratify()], [cia_sample_pixels()]).
#'
#' @param crowns path of the crowns (polygons, projected CRS in metres).
#' @param layer layer (default: the first one).
#' @param min_dist_edge inner buffer (m) used for `area_inner_m2`.
#' @return A data.frame: the attributes, `area_m2` and `area_inner_m2` (area left after the inner buffer; 0 when
#'   the crown disappears).
#' @export
cia_crowns_table <- function(crowns, layer = NULL, min_dist_edge = 2) {
   crowns <- normalizePath(crowns, winslash = "/", mustWork = TRUE)
   res <- .cia_call("sample", "attributes", crowns = crowns, layer = layer, min_dist_edge = min_dist_edge,
                    .echo = FALSE)
   cols <- unlist(res$columns)
   df <- as.data.frame(lapply(seq_along(cols), function(j) {
      v <- lapply(res$rows, `[[`, j)
      v[vapply(v, is.null, TRUE)] <- NA
      unlist(v)
   }), stringsAsFactors = FALSE)
   names(df) <- cols
   df
}

#' Stratified selection of crowns
#'
#' Keeps at most `n` crowns in each stratum (combination of the values of the columns `by`): all the crowns of
#' the small strata (rare species, rare status) and a random draw of `n` in the large ones. For example
#' `by = "tx_sp_lvl"` keeps every species while limiting the dominant ones; `by = c("tx_sp_lvl", "deciduous")`
#' also balances a status. Plain R: easy to replace by any other rule.
#'
#' @param x data.frame of the crowns (e.g. [cia_crowns_table()]).
#' @param by column(s) defining the strata. Missing values (NA) form their own stratum.
#' @param n maximum number of crowns per stratum.
#' @param seed seed of the random draw (the same seed gives the same selection).
#' @return The selected rows of `x`, with in attribute "strata" a data.frame: stratum, available, selected.
#' @export
cia_stratify <- function(x, by, n, seed = 1) {
   miss <- setdiff(by, names(x))
   if (length(miss)) stop("no column(s) ", paste(miss, collapse = ", "), call. = FALSE)
   key <- do.call(paste, c(lapply(by, function(b) ifelse(is.na(x[[b]]), "<NA>", as.character(x[[b]]))), sep = " | "))
   old <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv()) else NULL
   on.exit(if (!is.null(old)) assign(".Random.seed", old, envir = globalenv()), add = TRUE)
   set.seed(seed)
   keep <- unlist(lapply(split(seq_len(nrow(x)), key), function(i) if (length(i) <= n) i else sort(sample(i, n))))
   keep <- sort(unname(keep))
   tab <- as.data.frame(table(stratum = key), stringsAsFactors = FALSE, responseName = "available")
   sel <- table(key[keep])
   tab$selected <- as.integer(sel[tab$stratum])
   tab$selected[is.na(tab$selected)] <- 0L
   out <- x[keep, , drop = FALSE]
   attr(out, "strata") <- tab[order(-tab$available), ]
   out
}

#' Fixed sample of pixels in each crown
#'
#' Draws once, inside each crown eroded by `min_dist_edge`, up to `n_per_crown` points on a regular grid of step
#' `spacing` (anchored on the origin of the CRS), and writes them to a GeoPackage of points. These points are then
#' given to [cia_extract()]: at every date, each point takes the features of the cell that contains it, so that each
#' point has a time series (the same pixels at every date, not a new random draw). The draw depends only on `seed`
#' and on the identifier of the crown: a crown keeps its points if the selection of crowns changes.
#'
#' @param crowns path of the crowns (polygons, projected CRS in metres).
#' @param out_file GeoPackage of points to write (layer "points"). Open it in QGIS to check.
#' @param id_col column identifying the crowns (unique values).
#' @param ids optional identifiers of the crowns to use (e.g. `cia_stratify(...)[[id_col]]`); default all.
#' @param spacing step of the grid of points, in m. Keep it >= the size of the cells of the feature maps (0.7 m
#'   for DINOv2, 0.8 m for DINOv3 at 5 cm) so that two points never fall in the same cell.
#' @param min_dist_edge inner buffer, in m (2 in the article): points at least this far from the edge of the crown.
#' @param n_per_crown maximum number of points per crown (all the points of the grid if 0).
#' @param min_points crowns with fewer points (small crowns) are left out.
#' @param seed seed of the draw.
#' @param keep_cols columns of the crowns copied to the points (default: all).
#' @param overwrite logical. The points of a run should not change once the extraction has started.
#' @return A list: output, crowns_in_file, crowns_asked, crowns_kept, crowns_too_small, points, and the parameters.
#' @export
cia_sample_pixels <- function(crowns, out_file, id_col, ids = NULL, spacing = 1, min_dist_edge = 2, n_per_crown = 20,
                              min_points = 5, seed = 1, keep_cols = NULL, overwrite = FALSE) {
   crowns <- normalizePath(crowns, winslash = "/", mustWork = TRUE)
   out_file <- normalizePath(out_file, winslash = "/", mustWork = FALSE)
   .cia_call("sample", "pixels", crowns = crowns, out_file = out_file, id_col = id_col,
             ids = if (is.null(ids)) NULL else I(ids), spacing = spacing, min_dist_edge = min_dist_edge,
             n_per_crown = as.integer(n_per_crown), min_points = as.integer(min_points), seed = as.integer(seed),
             keep_cols = if (is.null(keep_cols)) NULL else I(keep_cols), overwrite = overwrite)
}
