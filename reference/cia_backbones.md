# Vision models available for the feature maps

Vision models available for the feature maps

## Usage

``` r
cia_backbones()
```

## Value

A data.frame: backbone (name to give to `backbone =`), timm_name,
patch_size (pixels of a token), tile_size and stride (defaults, pixels),
embed_dim (number of features), weights (`"hub"`: downloaded from
Hugging Face at first use; `"local file"`: to give with `weights =`),
licence, description.

## Examples

``` r
if (FALSE) { # \dontrun{
cia_backbones()
} # }
```
