# Data and Results Availability

This repository contains data and generated outputs used for the manuscript:

**Adaptive Anomaly-Constrained Compact-Support IDW for Suppressing Localized High-Value Diffusion in Sparse Spatial Fields**

## Rainfall data

The rainfall files in `data/raw/` and `data/processed/` are included to support reproduction of the rainfall interpolation experiments reported in the manuscript. Users should cite the original meteorological data source described in the manuscript when reusing these data.

If the original rainfall source imposes redistribution restrictions, users must follow the terms of that source. The repository copy is provided for academic reproducibility of the associated manuscript.

## Meuse soil heavy-metal data

The Meuse dataset in `meuse_dataset/` was extracted from the CRAN `sp` package and converted to CSV.

Original documentation:

- https://search.r-project.org/CRAN/refmans/sp/html/meuse.html
- https://search.r-project.org/CRAN/refmans/sp/html/meuse.grid.html

Users of the Meuse data should cite the original sources listed in the `sp` package documentation.

## Generated outputs

Generated tables, figures, raster files, and GIS layers under `outputs/` are provided for reproducibility and verification of the manuscript results.

Unless otherwise restricted by the source data terms, generated outputs in this repository may be reused for academic and non-commercial research with attribution to the associated manuscript and this repository.
