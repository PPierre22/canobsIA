# canobsIA 0.1.0

* First version. Code of DL_pheno (Hadrien Tulet) imported with its history in `legacy/DL_pheno`.
* `cia_setup()`: Python environment (conda-forge + torch GPU or CPU + timm), separate from the one of canobsR.
* `cia_crop_mosaic()`: square crop of a mosaic, to test on a small area.
* `cia_benchmark()`: test bench (speed, precisions, batch sizes; checks of the legacy mode) with a written report.
* Provenance in the GeoTIFF metadata with the conventions of canobsR (`CANOBS_FEATURES_*`, `CANOBS_*` of the mosaic kept).
* `cia_features(precision = "fp16")`: mixed precision on GPU.
* `cia_features()`: DINOv2 feature maps of orthomosaics, modes `"v2"` (corrected) and `"legacy"` (exact
  reproduction of `feature_maps_gen.py`, checked by a test against the original script).
