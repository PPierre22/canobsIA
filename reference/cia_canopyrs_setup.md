# Installs CanopyRS, for `cia_crowns_segmentation()`

Optional: only needed by
[`cia_crowns_segmentation()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_segmentation.md).
Downloads the code of
[CanopyRS](https://github.com/hugobaudchon/CanopyRS) (fixed version),
the few Python packages that it needs in addition to those of canobsIA,
and the weights of its two models, in one folder. The Python environment
made by
[`cia_setup()`](https://ppierre22.github.io/canobsIA/reference/cia_setup.md)
is used but not modified, and nothing is compiled: deleting the folder
removes everything.

## Usage

``` r
cia_canopyrs_setup(dir = NULL, weights_from = NULL)
```

## Arguments

- dir:

  folder of the installation (about 4 GB), empty or not created yet.
  Remembered for the next sessions.

- weights_from:

  optional folder that already holds the weights
  `dino_swinL_multi_NQOS.pth` and `sam2_hiera_large.pt` (e.g. copied
  from another computer), which are then not downloaded.

## Value

A list (invisibly): `dir`, `ready`.

## Details

If the installation is interrupted, run the function again: it resumes.
CanopyRS, detrex, detectron2, geodataset, SAM 2 and the weights are
distributed by their authors under the Apache 2.0 licence.

## Examples

``` r
if (FALSE) { # \dontrun{
cia_canopyrs_setup("D:/canopyrs")
} # }
```
