# Diagnosis of the OpenMP runtimes (OMP: Error \#15)

Imports the libraries of the environment one by one (numpy, Pillow,
rasterio, torch, timm, scikit-learn, geopandas, torchgeo), runs a small
computation with each, and lists the OpenMP runtimes that each one
loads. On Windows, torch from pip brings the Intel runtime
(libiomp5md.dll); if a conda-forge package brings the LLVM one
(libomp.dll) and both start in the same process, Python stops with "OMP:
Error \#15". The diagnosis allows both runtimes so that it can go to the
end.

## Usage

``` r
cia_openmp_report()
```

## Value

A list: `steps` (new runtimes at each step), `runtimes`, `conflict`
(TRUE if libiomp5md and libomp are both loaded).

## Details

When the conflict is confirmed,
`options(canobsIA.openmp_duplicate = TRUE)` allows both runtimes in the
computations of canobsIA (variable KMP_DUPLICATE_LIB_OK of the Intel
runtime). This is not the default: Intel does not guarantee it.
[`cia_selftest()`](https://ppierre22.github.io/canobsIA/reference/cia_selftest.md)
then checks that a feature map of a known image is still exact.
