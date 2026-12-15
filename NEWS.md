# canobsIA 0.1.0

* First version. Code of DL_pheno (Hadrien Tulet) imported with its history in `legacy/DL_pheno`.
* `cia_setup()`: Python environment (conda-forge + torch GPU or CPU + timm), separate from the one of canobsR.
* `cia_crop_mosaic()`: square crop of a mosaic, to test on a small area.
* `cia_features()`: DINOv2 feature maps of orthomosaics, modes `"v2"` (corrected) and `"legacy"` (exact
  reproduction of `feature_maps_gen.py`, checked by a test against the original script).
