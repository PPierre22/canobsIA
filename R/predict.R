#' Coefficient sets available for the prediction of deciduousness
#'
#' @return A data.frame: coefs (name to give to [cia_predict_deciduousness()]), description, features_mode (mode of
#'   the feature maps the coefficients were trained on), output.
#' @export
cia_coefs <- function() {
   res <- .cia_call("predict", "available", .echo = FALSE)
   .rows_df(res, c("coefs", "description", "features_mode", "output"))
}

#' Maps of deciduousness predicted from feature maps
#'
#' Applies a logistic regression to every cell of feature maps made by [cia_features()]. The coefficients are stored
#' in the package (one set per name, see [cia_coefs()]), not in a pickle: the result does not depend on the version
#' of scikit-learn. A test checks that the predictions are those of scikit-learn's `predict_proba`.
#'
#' * `coefs = "HT"`: regression of Hadrien Tulet (DL_pheno), trained on the legacy feature maps with normalised
#'   tiles: use it on maps of `cia_features(mode = "legacy_norm")` only (maps of modes legacy and v2 are refused).
#'   Its output is, as in his script, the probability of his class 0 = leafy, i.e. P(leaf), written x 254 in uint8
#'   (255 = nodata).
#'
#' The legacy feature maps have no nodata: give the mosaics (`mosaics =`), or keep the maps made by canobsIA (which
#' record their mosaic), so that the cells outside the mosaic are set to nodata.
#'
#' @param features feature maps (.tif files) and/or folders.
#' @param out_dir output folder; files `<date>_<site>_..._pred_<coefs>.tif`.
#' @param coefs name of the coefficient set, see [cia_coefs()].
#' @param mosaics optional orthomosaics (files and/or folders), matched by date to the feature maps, for the nodata.
#' @param dtype `"uint8"` (p x 254, 255 = nodata, as the maps of H. Tulet) or `"float32"` (p, NaN = nodata).
#' @param overwrite logical. Recomputes the maps that exist.
#' @param pattern optional regular expression that the names of the feature maps must match.
#' @param force logical. Applies the coefficients even to feature maps of another mode (meaningless values).
#' @return A data.frame: features, date, output, status, seconds, mean_p (mean probability over the valid cells),
#'   frac_above_0_5, n_cells, error.
#' @examples
#' \dontrun{
#' f <- cia_features("D:/canobs/Bouamir/ORTHO_aligned", "D:/canobs/Bouamir/FEATURES_legacy", mode = "legacy_norm")
#' p <- cia_predict_deciduousness(f$output, "D:/canobs/Bouamir/PRED_HT", coefs = "HT")
#' terra::plot(terra::rast(p$output[1]))
#' }
#' @export
cia_predict_deciduousness <- function(features, out_dir, coefs = "HT", mosaics = NULL, dtype = c("uint8", "float32"),
                                      overwrite = FALSE, pattern = NULL, force = FALSE) {
   dtype <- match.arg(dtype)
   features <- normalizePath(features, winslash = "/", mustWork = TRUE)
   if (!is.null(mosaics)) mosaics <- normalizePath(mosaics, winslash = "/", mustWork = TRUE)
   dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
   out_dir <- normalizePath(out_dir, winslash = "/")
   res <- .cia_call("predict", "run", features = I(features), out_dir = out_dir, coefs = coefs,
                    mosaics = if (is.null(mosaics)) NULL else I(mosaics), dtype = dtype, overwrite = overwrite,
                    pattern = pattern, force = force)
   df <- .rows_df(res, c("features", "date", "output", "status", "seconds", "mean_p", "frac_above_0_5", "n_cells",
                         "error"))
   n_err <- sum(df$status == "error")
   if (n_err) warning(n_err, " map(s) failed: see the column `error`.", call. = FALSE)
   df
}
