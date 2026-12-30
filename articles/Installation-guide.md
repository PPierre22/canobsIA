# Installation

canobsIA is installed in a few commands typed in R (RStudio or not): one
installs the R package,
[`cia_setup()`](https://ppierre22.github.io/canobsIA/reference/cia_setup.md)
installs what canobsIA needs outside R (Python, torch, timm), and
[`cia_selftest()`](https://ppierre22.github.io/canobsIA/reference/cia_selftest.md)
checks it.

``` r

install.packages("remotes")
remotes::install_github("PPierre22/canobsIA")
canobsIA::cia_setup()
canobsIA::cia_selftest()
canobsIA::cia_info()

# ---- optional: segmentation of the tree crowns, cia_crowns_segmentation() ----
canobsIA::cia_canopyrs_setup("D:/canopyrs")      # once: 4 GB in a folder of its own
```

## What is installed, and why

canobsIA is a thin R package. The computations are done by **canobsia**,
a Python package shipped inside canobsIA, with libraries that have no R
equivalent: **torch** (deep learning, on GPU) and **timm** (the vision
models DINOv2 and DINOv3). Python runs in a dedicated **conda
environment**, `canobsia`, always in a separate process: it never
interferes with the GDAL of `terra` and `sf`, with canobsR, or with
other Python installations.

| Component | Needed for | Installed by |
|----|----|----|
| R package canobsIA | everything | `remotes::install_github()` |
| conda (Miniforge if you have none; the one of canobsR is reused) | the Python environment | [`cia_setup()`](https://ppierre22.github.io/canobsIA/reference/cia_setup.md) |
| environment `canobsia`: Python 3.12, rasterio, geopandas, pyarrow, torch, timm | everything | [`cia_setup()`](https://ppierre22.github.io/canobsIA/reference/cia_setup.md) |
| weights of DINOv3 ViT-S/16 (~90 MB) | phenophases | downloaded at first use, or [`cia_download_weights()`](https://ppierre22.github.io/canobsIA/reference/cia_download_weights.md) |
| CanopyRS and its weights (4 GB, optional) | [`cia_crowns_segmentation()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_segmentation.md) | [`cia_canopyrs_setup()`](https://ppierre22.github.io/canobsIA/reference/cia_canopyrs_setup.md) |
| R package writexl | Excel output of [`cia_pheno_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns.md) | `install.packages("writexl")` |
| NVIDIA GPU and its driver | 10 to 50 times faster than the CPU | you |

Disk space: about 6 GB for the environment with the CUDA build of torch
(2 GB with the CPU build).

DINOv3 ViT-S/16 is the vision model used by the phenophase models of the
package.
[`cia_features()`](https://ppierre22.github.io/canobsIA/reference/cia_features.md)
and
[`cia_extract()`](https://ppierre22.github.io/canobsIA/reference/cia_extract.md)
can compute the features of other vision models, listed by
[`cia_backbones()`](https://ppierre22.github.io/canobsIA/reference/cia_backbones.md);
the weights of each one are downloaded at its first use (see the
tutorial “Feature maps”).

## GPU or CPU

`cia_setup(gpu = "auto")` installs the CUDA build of torch when
`nvidia-smi` finds a GPU, else the CPU build. Force it with
`gpu = "cuda"` or `gpu = "cpu"`; `torch_index =` chooses another CUDA
version.
[`cia_info()`](https://ppierre22.github.io/canobsIA/reference/cia_info.md)
then says whether torch sees the GPU (`cuda_available`, `gpus`,
`device_auto`). After a new driver or a new GPU, run
`cia_setup(reinstall = TRUE)`.

Order of magnitude, measured on a laptop GPU (NVIDIA RTX 2000 Ada, 8
GB):
[`cia_pheno_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns.md)
and
[`cia_pheno_maps()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_maps.md)
take about 2 s per hectare and per date each (DINOv3 on the 5 cm
mosaic); a 300 ha observatory, about 10 min per date.

## Computers without internet, clusters

DINOv3 is downloaded from the Hugging Face Hub at first use (the message
“unauthenticated requests to the HF Hub” is only a warning). Without
internet, save the weights on a computer that has it, copy the folder,
then point to it:

``` r

cia_download_weights("dinov3_vits16", "D:/weights")          # on a computer with internet
Sys.setenv(CANOBSIA_WEIGHTS_DIR = "D:/weights")              # or weights_dir = "D:/weights" in each call
```

On a cluster, the conda environment is made from
`inst/python/environment.yml` (or by
[`cia_setup()`](https://ppierre22.github.io/canobsIA/reference/cia_setup.md)
on Linux) and the computations run without R, with `python -m canobsia`
(see the tutorial on phenophases and `inst/slurm/`).

## Updating

``` r

remotes::install_github("PPierre22/canobsIA")
canobsIA::cia_setup()        # only when the news of the version say that the environment changed
```

## When something goes wrong

- [`cia_selftest()`](https://ppierre22.github.io/canobsIA/reference/cia_selftest.md)
  runs the Python part on a small synthetic mosaic and says which step
  fails.
- “OMP: Error \#15” on Windows:
  [`cia_openmp_report()`](https://ppierre22.github.io/canobsIA/reference/cia_openmp_report.md)
  finds the programs that load another OpenMP runtime.
- Certificates of an institutional proxy: `cia_setup(ssl_verify = ...)`,
  see
  [`?cia_setup`](https://ppierre22.github.io/canobsIA/reference/cia_setup.md).
- Report a bug with the output of
  [`cia_info()`](https://ppierre22.github.io/canobsIA/reference/cia_info.md):
  <https://github.com/PPierre22/canobsIA/issues>.
