# canobsIA 0.2.0

* Training data in separate steps (script `inst/scripts/donnees_entrainement.R`): `cia_list_mosaics()` (headers
  only, mosaics left on the server), `cia_crowns_table()`, `cia_stratify()`, `cia_sample_pixels()` (fixed pixels,
  the same at every date), `cia_extract()`, `cia_read_crowns()`.
* `cia_extract()`: features of points (or of the cells of polygons) for series of orthomosaics and several
  backbones, written to Parquet without writing the feature maps, with the colour of each cell (R, G, B,
  valid_frac) for filtering; each mosaic read (and copied with `cache_dir`) once for all the backbones;
  restartable, log, status per mosaic, parameters of the run frozen and checked at restart, `shard` for parallel
  jobs; `cia_extract_status()`.
* Backbones: DINOv2 S/B/L, DINOv2 with registers, DINOv2 Pl@ntNet (local weights), DINOv3 web S/S+/B/L and
  satellite L (`cia_backbones()`); arguments `backbone`, `tile_size`, `resolution` in `cia_features()`.
* `cia_download_weights()` and `weights_dir` / `CANOBSIA_WEIGHTS_DIR`: computers without internet access.
* `cia_compare()`: comparison of configurations (backbones, strides) before a large computation.
* Provenance: fingerprint (SHA-256) of the weights and of the Python code, GPU, CUDA / ROCm versions.
* Python environment: pyarrow, timm >= 1.0.20 (DINOv3). Run `cia_setup()` again to update it.

# canobsIA 0.1.0

* First version. Code of DL_pheno (Hadrien Tulet) imported with its history in `legacy/DL_pheno`.
* `cia_setup()`: Python environment (conda-forge + torch GPU or CPU + timm), separate from the one of canobsR.
* `cia_crop_mosaic()`: square crop of a mosaic, to test on a small area.
* `cia_benchmark()`: test bench (speed, precisions, batch sizes; checks of the legacy mode) with a written report.
* Provenance in the GeoTIFF metadata with the conventions of canobsR (`CANOBS_FEATURES_*`, `CANOBS_*` of the mosaic kept).
* `cia_features(precision = "fp16")`: mixed precision on GPU.
* `cia_features()`: DINOv2 feature maps of orthomosaics, modes `"v2"` (corrected) and `"legacy"` (exact
  reproduction of `feature_maps_gen.py`, checked by a test against the original script).
