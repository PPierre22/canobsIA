# Saves the weights of backbones for computers without internet access

Downloads the public weights of `backbones` (Hugging Face, through timm)
and saves them in `out_dir` as `<backbone>.safetensors`. On the computer
without internet (e.g. the nodes of a GPU cluster), copy the folder and
give it as `weights_dir =` to
[`cia_features()`](https://ppierre22.github.io/canobsIA/reference/cia_features.md)
/
[`cia_extract()`](https://ppierre22.github.io/canobsIA/reference/cia_extract.md),
or set the environment variable `CANOBSIA_WEIGHTS_DIR`. The weights of
`"dinov2_vitb14_reg4_plantnet"` are not on Hugging Face: give the file
of Pl@ntNet with `weights =`.

## Usage

``` r
cia_download_weights(backbones = "dinov2_vits14", out_dir)
```

## Arguments

- backbones:

  names, see
  [`cia_backbones()`](https://ppierre22.github.io/canobsIA/reference/cia_backbones.md).

- out_dir:

  output folder.

## Value

A data.frame: backbone, status, file, sha256 (fingerprint of the
weights, recorded in every output).
