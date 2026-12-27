# Installs the Python environment of canobsIA

Creates a conda environment (conda-forge) with Python, rasterio and
geopandas, then installs torch (GPU or CPU build), timm and, for the
legacy feature maps, torchgeo \< 0.8. Uses the conda of canobsR if
[`canobsR::canobs_setup()`](https://umr-amap.github.io/canobsR/reference/canobs_setup.html)
was run, or any conda / Miniforge found on the computer; if there is
none, installs Miniforge for the current user, as
[`canobsR::canobs_setup()`](https://umr-amap.github.io/canobsR/reference/canobs_setup.html)
does (same folder: both packages share it), without administrator rights
and without changing the PATH.

## Usage

``` r
cia_setup(
  envname = "canobsia",
  conda = "auto",
  conda_dir = NULL,
  ask = interactive(),
  gpu = c("auto", "cuda", "cpu"),
  torch_index = NULL,
  legacy = TRUE,
  reinstall = FALSE,
  ssl_verify = "auto",
  mirror = TRUE
)
```

## Arguments

- envname:

  name of the conda environment.

- conda:

  path of the conda executable. `"auto"`: the conda of canobsR, else one
  found on this computer, else Miniforge is installed in `conda_dir`.
  `"miniforge"`: always the Miniforge of `conda_dir` (installed if
  absent).

- conda_dir:

  where to install Miniforge. Default:
  `%LOCALAPPDATA%/canobs/miniforge3` on Windows,
  `~/.local/share/canobs/miniforge3` elsewhere (the folder of canobsR),
  or `C:/canobs-miniforge3` if the Windows user folder contains spaces
  or accents.

- ask:

  logical. Asks before installing Miniforge (default: in interactive
  sessions).

- gpu:

  "auto" (CUDA build of torch if an NVIDIA GPU is found), "cuda" or
  "cpu".

- torch_index:

  URL of the pip index of torch, or NULL for the default: on Linux the
  build of PyPI (CUDA included); on Windows
  `https://download.pytorch.org/whl/cu128` for a GPU (PyPI only has CPU
  builds there); `https://download.pytorch.org/whl/cpu` for the CPU on
  Windows and Linux. Choose the CUDA version that the NVIDIA driver
  supports (see <https://pytorch.org/get-started/locally/>).

- legacy:

  logical. Also installs torchgeo \< 0.8, needed by
  `cia_features(mode = "legacy")`.

- reinstall:

  logical. Removes and recreates the environment.

- ssl_verify:

  certificates used for HTTPS (conda, pip, downloads of the model
  weights). `"auto"` (default): the certificate remembered by a previous
  `cia_setup()` or by
  [`canobsR::canobs_setup()`](https://umr-amap.github.io/canobsR/reference/canobs_setup.html)
  if any, else the certificate store of the operating system (it holds
  the certificates that the IT of an institution installs when its
  network inspects HTTPS, the cause of "CondaSSLError ...
  CERTIFICATE_VERIFY_FAILED"). Or the path of a CA certificate file
  (`.pem` or `.crt`, given by the IT), added to the certificates of
  conda and remembered.

- mirror:

  logical. If conda-forge cannot be reached at `conda.anaconda.org`, try
  its mirror `repo.prefix.dev` (same packages).

## Value

The configuration (invisibly), also saved for the next sessions (see
[`cia_config()`](https://ppierre22.github.io/canobsIA/reference/cia_config.md)).
