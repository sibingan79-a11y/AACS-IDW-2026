# Meuse river heavy metal dataset

Source: CRAN `sp` package, version 2.2-1.

Download URL:
https://cran.r-project.org/src/contrib/sp_2.2-1.tar.gz

Documentation:
https://search.r-project.org/CRAN/refmans/sp/html/meuse.html

## Files

- `meuse.csv`: 155 topsoil sampling points with coordinates, heavy metal concentrations, and environmental covariates.
- `meuse_grid.csv`: 3103 prediction grid cells covering the Meuse study area.
- `meuse_riv.csv`: Meuse river boundary coordinates from the `sp` package.
- `meuse_area.csv`: Study area boundary coordinates from the `sp` package.
- `*.rda`: Original R data files extracted from the CRAN source package.
- `*_documentation.Rd`: Original R documentation files extracted from the CRAN source package.

## Main variables in `meuse.csv`

- `x`, `y`: RDH / Netherlands topographical map coordinates, in meters.
- `cadmium`, `copper`, `lead`, `zinc`: topsoil heavy metal concentrations in mg/kg soil.
- `elev`: relative elevation above the local river bed, in meters.
- `dist`: normalized distance to the Meuse river.
- `om`: organic matter percentage.
- `ffreq`: flooding frequency class.
- `soil`: soil type class.
- `lime`: lime presence class.
- `landuse`: land-use class.
- `dist.m`: distance to the Meuse river in meters.

## Notes for interpolation experiments

For a transferability test of the improved IDW method, `zinc` or `cadmium` are suitable response variables because they show strong local high values and positive skewness. The original R documentation states that the coordinates use Dutch RDH map coordinates; the common CRS used in `sp` examples is EPSG:28992.
