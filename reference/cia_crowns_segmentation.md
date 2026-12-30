# Segmentation of the tree crowns of orthomosaics

Draws the outline of the visible tree crowns of each RGB orthomosaic,
with a pretrained segmentation model: nothing to train or to digitize.
Each mosaic (date) is processed on its own and gives one GeoPackage,
which can be used as the crowns of
[`cia_pheno_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns.md).
With several dates of the same site,
[`cia_crowns_vote()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_vote.md)
then keeps the crowns that are found again from one date to the next.
Tutorial:
[`vignette("Crowns-segmentation", "canobsIA")`](https://ppierre22.github.io/canobsIA/articles/Crowns-segmentation.md).

## Usage

``` r
cia_crowns_segmentation(
  mosaics,
  out_dir,
  model = "canopyrs",
  score = 0.3,
  device = c("auto", "cuda", "cpu"),
  dir = NULL,
  keep_work = FALSE,
  overwrite = FALSE
)
```

## Arguments

- mosaics:

  paths of RGB orthomosaics (`.tif`, projected CRS in metres).

- out_dir:

  output folder. A mosaic whose output is already there is not computed
  again.

- model:

  segmentation model: "canopyrs".

- score:

  minimum score of the detector, between 0 and 1. Lower: more crowns,
  but more doubtful ones.

- device:

  "auto" (GPU if there is one), "cuda" or "cpu" (very slow).

- dir:

  folder of CanopyRS (default: the one of the last
  [`cia_canopyrs_setup()`](https://ppierre22.github.io/canobsIA/reference/cia_canopyrs_setup.md)).

- keep_work:

  logical. Keeps the intermediate files (tiles, boxes, masks) in
  `out_dir/_work`.

- overwrite:

  logical. Computes again the mosaics already done.

## Value

A data.frame (invisibly), one row per mosaic: `mosaic`, `output`,
`status`, `crowns`, `minutes`. Each output is a GeoPackage
`<mosaic>_crowns.gpkg` with one polygon per crown: `crown_id`,
`score_detector`, `score_segmenter`, `score` (geometric mean of both)
and `area_m2`.

## Details

`model = "canopyrs"` (the only model for now) runs CanopyRS: a detector
(DINO, Swin-L) finds the crowns, then SAM 2 draws their outline. Install
it once with
[`cia_canopyrs_setup()`](https://ppierre22.github.io/canobsIA/reference/cia_canopyrs_setup.md).

Needs an NVIDIA GPU with about 6.5 GB of free memory: nothing else can
use an 8 GB GPU at the same time. About 3 minutes for 5 ha on a laptop
GPU (RTX 2000 Ada). Not tested yet on a whole mosaic of an observatory:
try first on an area cut with
[`cia_crop_mosaic()`](https://ppierre22.github.io/canobsIA/reference/cia_crop_mosaic.md).
Keep a margin of about 40 m around the area of interest, so that the
crowns of its edges are seen whole. The crowns are predictions: check
them before using them as references.

## Credits

The segmentation is the work of the authors of
[CanopyRS](https://github.com/hugobaudchon/CanopyRS) (Hugo Baudchon,
Arthur Ouaknine, Martin Weiss, Mélisande Teng, Thomas R. Walla, Antoine
Caron-Guay, Christopher Pal and Etienne Laliberté), who wrote the
pipeline and trained the detector. canobsIA only calls it: **please cite
their paper when you use this function** (see References). CanopyRS
relies on detrex and detectron2 (DINO detector), SAM 2 (Meta) and
geodataset. The code and the weights keep their Apache 2.0 licence.

CanopyRS is made for Linux. canobsIA ported it to Windows: the compiled
operation of the detector is replaced by an equivalent in PyTorch and
the worker processes by threads, when CanopyRS is loaded; its code and
its weights are not modified. On two areas of 220 m x 220 m (Bouamir,
Mbalmayo), 96 to 97 % of the crowns of the original Linux version are
found again on Windows with nearly the same outline (IoU of 0.9 or
more). Problems of this port should be reported to canobsIA, not to the
authors of CanopyRS.

## References

Baudchon H., Ouaknine A., Weiss M., Teng M., Walla T. R., Caron-Guay A.,
Pal C., Laliberté E. (2026). SelvaBox: A high-resolution dataset for
tropical tree crown detection. *The Fourteenth International Conference
on Learning Representations*.
<https://openreview.net/forum?id=GH7z1RURL6>

## Examples

``` r
if (FALSE) { # \dontrun{
r <- cia_crowns_segmentation("D:/Mbalmayo/crop.tif", "D:/Mbalmayo/canobs_results/segmentation/crowns")
crowns <- terra::vect(r$output)
} # }
```
