# canobsia (Python)

Core of the R package canobsIA: deep learning analyses of the RGB orthomosaics of the canobs drone observatories.
It is run by R in a separate process (`python -m canobsia ...`), and can also be used on its own:

```bash
python -m canobsia info
python -m canobsia selftest
python -m canobsia features /data/Bouamir/ORTHO -o /data/Bouamir/FEATURES --mode v2 --device cuda
```

See the README of the repository for the modes `v2` and `legacy` of the feature maps.
