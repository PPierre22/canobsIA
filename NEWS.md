# canobsIA 0.4.0

* `cia_crowns_segmentation()`: segmentation of the visible tree crowns of orthomosaics, one GeoPackage per mosaic,
  with the pretrained models of [CanopyRS](https://github.com/hugobaudchon/CanopyRS) (DINO detector, then SAM 2;
  `model = "canopyrs"`). CanopyRS is ported to Windows, without compilation.
* `cia_canopyrs_setup()` installs CanopyRS (code, additional packages, weights: 4 GB) in one folder. Optional: the
  Python environment of canobsIA is used as it is, never modified.
* `cia_crowns_vote()`: vote between dates. From the crowns drawn on each mosaic of a site, one GeoPackage with the crowns
  found again at several dates and their common outline. A date can be added later without computing the others again.
* New tutorial, *Segmentation of tree crowns*: a new site, then a new date on a site already processed.

# canobsIA 0.3.3

* Logo of the package (the tree of canobsR drawn with falling 0s and 1s), fixed and animated; script in
  `inst/scripts/logo/`.
* README: links to the website for every function and every tutorial, example of maps of phenophases at Mbalmayo,
  other vision models than DINOv3.
* Ninon Besson, who made all the reference labels, added to the authors.
* The reference labels stay out of the repository: `.gitignore` refuses the files of labels, crowns and tables.

# canobsIA 0.3.2

* `cia_pheno_maps()` : les mosaïques alignées d'un site dont la grille de cellules est décalée d'une fraction de
  cellule par rapport à la première (coins différents d'un nombre de pixels qui n'est pas un multiple de la taille
  de patch) ne provoquent plus d'erreur. Elles sont lues à la cellule la plus proche de la grille commune (erreur
  au plus d'une demi-cellule, 0,4 m), avec un message. Les fichiers de la passe 1 déjà faits restent valables.

# canobsIA 0.3.1

* `cia_pheno_maps(mask =, mask_value =)`: areas left out of the maps (river, rocks...), as in `terra::mask()`;
  the mask is used in pass 2 only, so it can be changed without computing DINOv3 again.
* `shard` in pass 2 of `cia_pheno_maps()` shares the sites; command line `python -m canobsia pheno-maps`, SLURM
  script `inst/slurm/pheno_maps_array.sh`.
* Aligned mosaics whose pixel size differs by rounding (about 1e-7) are accepted by `cia_pheno_maps()`.
* README with a typical run and the list of all the functions; tutorials (`vignettes/`): installation,
  phenophases, models, feature maps, training data; website built by pkgdown.
* Scripts of the training of the models of the package: `inst/scripts/reentrainement/22_*.py`, `23_*.py`.

# canobsIA 0.3.0

* Phenophases: `cia_models()`, `cia_pheno_crowns()` (label L, D, F or DL per crown and date, Excel file like the
  files of reference labels, or CSV), `cia_pheno_maps()` (maps of the probabilities of L, D and F at 0.8 m, or
  0.4 m with `fine = TRUE`, in two passes that can be shared between GPUs), `cia_pheno_crowns_from_maps()`.
* Models `tempcnn_couronne` and `tempcnn_pixel` (DINOv3 ViT-S/16 + raw colour, TempCNN over 2 images before and
  2 after), trained on the reference labels of Bouamir and Mbalmayo.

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
