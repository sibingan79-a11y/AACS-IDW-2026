# Adaptive Anomaly-Constrained Compact-Support IDW

This repository contains the code, datasets, and generated results for the manuscript:

**Adaptive Anomaly-Constrained Compact-Support IDW for Suppressing Localized High-Value Diffusion in Sparse Spatial Fields**

The project implements **AACS-IDW** (Adaptive Anomaly-Constrained Compact-Support Inverse Distance Weighting), a deterministic spatial interpolation method designed to preserve localized high-value cores while suppressing nonphysical far-field diffusion and bull's-eye artifacts in sparse spatial fields.

## Repository Contents

```text
data/
  raw/                         Raw rainfall observations used in the rainfall case
  processed/                   Processed rainfall data used by the scripts
meuse_dataset/                 Meuse river soil heavy-metal dataset from the R sp package
src/                           Core AACS-IDW implementation and utilities
scripts/                       Reproducible experiment and export scripts
outputs/
  tables/                      Validation metrics and manuscript tables
  figures/                     Generated figures
  qgis/                        CSV exports for GIS visualization
  arcgis_tif/                  Raster outputs
  arcgis_tif_projected/        Projected raster/vector outputs for the rainfall case
  case3_meuse_zinc/            Case 3 Meuse zinc outputs and GIS layers
```

## Main Method

The core implementation is in `src/aacs_idw.py`. AACS-IDW extends standard IDW by:

1. detecting locally anomalous high-value observations using a local median/MAD score and a global high-value gate;
2. assigning an adaptive compact-support radius to activated anomalous observations;
3. applying anomaly-score-based local attenuation;
4. using a smooth compact-support kernel to suppress far-field leakage while retaining standard IDW behavior for ordinary observations.

## Datasets

### Case 1 and Case 2: sparse rainfall fields

The rainfall dataset is stored in:

- `data/raw/rainfall_ragasa.csv`
- `data/processed/rainfall_ragasa_processed.csv`

These files contain station-level hourly rainfall observations used to validate AACS-IDW under sparse, high-value rainfall fields.

### Case 3: Meuse zinc sparse-sampling validation

The independent non-rainfall validation case uses the Meuse river soil heavy-metal dataset:

- `meuse_dataset/meuse.csv`
- `meuse_dataset/meuse_grid.csv`

The Meuse data were extracted from the CRAN `sp` package and converted to CSV for reproducibility. The zinc concentration field is used as the transferability case.

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux or macOS, activate the environment with:

```bash
source .venv/bin/activate
```

## Quick Check

Run the environment and data check:

```bash
python scripts/00_check_environment.py
```

## Reproducing Key Results

The scripts are numbered in the approximate order used for the manuscript experiments.

```bash
python scripts/01_prepare_data.py
python scripts/02_run_loocv.py
python scripts/04_final_loocv_summary.py
python scripts/09_ablation_table2.py
python scripts/09b_ablation_morphology_metrics.py
python scripts/10_generate_fig5_lambda_eta_sensitivity.py
python scripts/12_select_case2_multiextreme_time.py
python scripts/13_case2_morphology_metrics.py
python scripts/15_create_table4_multitime_validation.py
python scripts/16_batch_multitime_morphology_metrics.py
python scripts/17_case3_meuse_zinc_sparse_validation.py
```

Optional GIS and figure exports:

```bash
python scripts/06_export_map_data_for_qgis.py
python scripts/06_generate_maps_svg.py
python scripts/07_rasterio_generate_aacs_tifs_projected.py
python scripts/08_generate_profile_figure.py
python scripts/18_export_case3_representative_layers.py
python scripts/18b_export_case3_representative_layers_10m.py
```

## Key Output Files

Rainfall validation:

- `outputs/tables/final_loocv_metrics_by_time.csv`
- `outputs/tables/final_summary_pooled.csv`
- `outputs/tables/table4_multitime_rainfall_validation.csv`
- `outputs/arcgis_tif_projected/`

Meuse zinc validation:

- `outputs/tables/case3_meuse_zinc_sparse_validation_replicates.csv`
- `outputs/tables/case3_meuse_zinc_sparse_validation_summary.csv`
- `outputs/tables/case3_meuse_zinc_sparse_validation_paired_reductions.csv`
- `outputs/case3_meuse_zinc/`

## Citation

If you use this repository, please cite the associated manuscript and this software/data repository. A machine-readable citation file is provided in `CITATION.cff`.

## License

Code is released under the MIT License. Data and generated results are described in `DATA_LICENSE.md`.
