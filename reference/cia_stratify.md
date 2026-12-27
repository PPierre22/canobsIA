# Stratified selection of crowns

Keeps at most `n` crowns in each stratum (combination of the values of
the columns `by`): all the crowns of the small strata (rare species,
rare status) and a random draw of `n` in the large ones. For example
`by = "tx_sp_lvl"` keeps every species while limiting the dominant ones;
`by = c("tx_sp_lvl", "deciduous")` also balances a status. Plain R: easy
to replace by any other rule.

## Usage

``` r
cia_stratify(x, by, n, seed = 1)
```

## Arguments

- x:

  data.frame of the crowns (e.g.
  [`cia_crowns_table()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_table.md)).

- by:

  column(s) defining the strata. Missing values (NA) form their own
  stratum.

- n:

  maximum number of crowns per stratum.

- seed:

  seed of the random draw (the same seed gives the same selection).

## Value

The selected rows of `x`, with in attribute "strata" a data.frame:
stratum, available, selected.
