# Self-test of the Python environment

Computes the feature map of a small synthetic mosaic with an untrained
DINOv2 (no download): checks that torch, timm and rasterio work together
on the default device.

## Usage

``` r
cia_selftest()
```

## Value

TRUE (invisibly) if the test passed; an error otherwise.
