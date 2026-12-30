# Package index

## Installation

- [`cia_setup()`](https://ppierre22.github.io/canobsIA/reference/cia_setup.md)
  : Installs the Python environment of canobsIA
- [`cia_selftest()`](https://ppierre22.github.io/canobsIA/reference/cia_selftest.md)
  : Self-test of the Python environment
- [`cia_info()`](https://ppierre22.github.io/canobsIA/reference/cia_info.md)
  : Versions of the Python environment of canobsIA
- [`cia_config()`](https://ppierre22.github.io/canobsIA/reference/cia_config.md)
  : Configuration saved by cia_setup()
- [`cia_download_weights()`](https://ppierre22.github.io/canobsIA/reference/cia_download_weights.md)
  : Saves the weights of backbones for computers without internet access
- [`cia_openmp_report()`](https://ppierre22.github.io/canobsIA/reference/cia_openmp_report.md)
  : Diagnosis of the OpenMP runtimes (OMP: Error \#15)

## Mosaics

- [`cia_list_mosaics()`](https://ppierre22.github.io/canobsIA/reference/cia_list_mosaics.md)
  : List the orthomosaics of one or several folders
- [`cia_crop_mosaic()`](https://ppierre22.github.io/canobsIA/reference/cia_crop_mosaic.md)
  : Crop of a small area of an orthomosaic, for tests

## Phenophases

Labels of tree crowns and maps of phenophases.

- [`cia_models()`](https://ppierre22.github.io/canobsIA/reference/cia_models.md)
  : Phenophase models stored in the package
- [`cia_pheno_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns.md)
  : Phenophase of tree crowns
- [`cia_pheno_maps()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_maps.md)
  : Maps of phenophase probabilities
- [`cia_pheno_crowns_from_maps()`](https://ppierre22.github.io/canobsIA/reference/cia_pheno_crowns_from_maps.md)
  : Phenophase of tree crowns from the maps

## Segmentation of tree crowns

Outlines of the crowns of orthomosaics, with CanopyRS (optional,
installed apart).

- [`cia_canopyrs_setup()`](https://ppierre22.github.io/canobsIA/reference/cia_canopyrs_setup.md)
  :

  Installs CanopyRS, for
  [`cia_crowns_segmentation()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_segmentation.md)

- [`cia_crowns_segmentation()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_segmentation.md)
  : Segmentation of the tree crowns of orthomosaics

- [`cia_crowns_vote()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_vote.md)
  : Crowns found again at several dates (vote between dates)

## Feature maps

- [`cia_features()`](https://ppierre22.github.io/canobsIA/reference/cia_features.md)
  : Feature maps of canobs orthomosaics
- [`cia_backbones()`](https://ppierre22.github.io/canobsIA/reference/cia_backbones.md)
  : Vision models available for the feature maps
- [`cia_compare()`](https://ppierre22.github.io/canobsIA/reference/cia_compare.md)
  : Compares feature configurations before a large computation
- [`cia_benchmark()`](https://ppierre22.github.io/canobsIA/reference/cia_benchmark.md)
  : Test bench of the feature maps on a real orthomosaic

## Deciduousness (first model of DL_pheno)

- [`cia_predict_deciduousness()`](https://ppierre22.github.io/canobsIA/reference/cia_predict_deciduousness.md)
  : Maps of deciduousness predicted from feature maps
- [`cia_coefs()`](https://ppierre22.github.io/canobsIA/reference/cia_coefs.md)
  : Coefficient sets available for the prediction of deciduousness

## Training data

- [`cia_crowns_table()`](https://ppierre22.github.io/canobsIA/reference/cia_crowns_table.md)
  : Attribute table of the crowns
- [`cia_stratify()`](https://ppierre22.github.io/canobsIA/reference/cia_stratify.md)
  : Stratified selection of crowns
- [`cia_sample_pixels()`](https://ppierre22.github.io/canobsIA/reference/cia_sample_pixels.md)
  : Fixed sample of pixels in each crown
- [`cia_extract()`](https://ppierre22.github.io/canobsIA/reference/cia_extract.md)
  : Features of fixed pixels of tree crowns over series of orthomosaics
  (training data)
- [`cia_extract_status()`](https://ppierre22.github.io/canobsIA/reference/cia_extract_status.md)
  : State of the extraction runs of a folder
- [`cia_read_crowns()`](https://ppierre22.github.io/canobsIA/reference/cia_read_crowns.md)
  : Reads the features of crowns written by cia_extract()
