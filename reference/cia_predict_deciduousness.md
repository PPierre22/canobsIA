# Maps of deciduousness predicted from feature maps

Applies a logistic regression to every cell of feature maps made by
[`cia_features()`](https://ppierre22.github.io/canobsIA/reference/cia_features.md).
The coefficients are stored in the package (one set per name, see
[`cia_coefs()`](https://ppierre22.github.io/canobsIA/reference/cia_coefs.md)),
not in a pickle: the result does not depend on the version of
scikit-learn. A test checks that the predictions are those of
scikit-learn's `predict_proba`.

## Usage

``` r
cia_predict_deciduousness(
  features,
  out_dir,
  coefs = "HT",
  mosaics = NULL,
  dtype = c("uint8", "float32"),
  overwrite = FALSE,
  pattern = NULL,
  force = FALSE
)
```

## Arguments

- features:

  feature maps (.tif files) and/or folders.

- out_dir:

  output folder; files `<date>_<site>_..._pred_<coefs>.tif`.

- coefs:

  name of the coefficient set, see
  [`cia_coefs()`](https://ppierre22.github.io/canobsIA/reference/cia_coefs.md).

- mosaics:

  optional orthomosaics (files and/or folders), matched by date to the
  feature maps, for the nodata.

- dtype:

  `"uint8"` (p x 254, 255 = nodata, as the maps of H. Tulet) or
  `"float32"` (p, NaN = nodata).

- overwrite:

  logical. Recomputes the maps that exist.

- pattern:

  optional regular expression that the names of the feature maps must
  match.

- force:

  logical. Applies the coefficients even to feature maps of another mode
  (meaningless values).

## Value

A data.frame: features, date, output, status, seconds, mean_p (mean
probability over the valid cells), frac_above_0_5, n_cells, error.

## Details

- `coefs = "HT"`: regression of Hadrien Tulet (DL_pheno), trained on the
  legacy feature maps with normalised tiles: use it on maps of
  `cia_features(mode = "legacy_norm")` only (maps of modes legacy and v2
  are refused). Its output is, as in his script, the probability of his
  class 0 = leafy, i.e. P(leaf), written x 254 in uint8 (255 = nodata).

The legacy feature maps have no nodata: give the mosaics (`mosaics =`),
or keep the maps made by canobsIA (which record their mosaic), so that
the cells outside the mosaic are set to nodata.

## Examples

``` r
if (FALSE) { # \dontrun{
f <- cia_features("D:/canobs/Bouamir/ORTHO_aligned", "D:/canobs/Bouamir/FEATURES_legacy", mode = "legacy_norm")
p <- cia_predict_deciduousness(f$output, "D:/canobs/Bouamir/PRED_HT", coefs = "HT")
terra::plot(terra::rast(p$output[1]))
} # }
```
