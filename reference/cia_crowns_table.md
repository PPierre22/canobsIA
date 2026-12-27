# Attribute table of the crowns

Reads the attributes of a GeoPackage (or shapefile) of crowns, without
the geometries, and adds their area, to choose and stratify the crowns
in R before drawing the pixels
([`cia_stratify()`](https://ppierre22.github.io/canobsIA/reference/cia_stratify.md),
[`cia_sample_pixels()`](https://ppierre22.github.io/canobsIA/reference/cia_sample_pixels.md)).

## Usage

``` r
cia_crowns_table(crowns, layer = NULL, min_dist_edge = 2)
```

## Arguments

- crowns:

  path of the crowns (polygons, projected CRS in metres).

- layer:

  layer (default: the first one).

- min_dist_edge:

  inner buffer (m) used for `area_inner_m2`.

## Value

A data.frame: the attributes, `area_m2` and `area_inner_m2` (area left
after the inner buffer; 0 when the crown disappears).
