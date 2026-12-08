# Dataset Source and License Documentation

## Dataset Name

**Breast Cancer Wisconsin (Diagnostic) Data Set (WDBC)**

## Official Source

- **Repository:** UCI Machine Learning Repository
- **Dataset Page:** https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- **Direct Data URL:** https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data
- **Documentation URL:** https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.names

## Creators and Donors

- **Creators:** Dr. William H. Wolberg, W. Nick Street, and Olvi L. Mangasarian (University of Wisconsin)
- **Donor:** Nick Street (November 1995)

## License & Citation

- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**) as published on the UCI Machine Learning Repository.
- **Usage:** Free to use, share, and adapt for academic, educational, and research purposes with proper attribution to the original creators and the UCI Machine Learning Repository.
- **Citation:**
  > Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B

## Dataset Description

Features are computed from a digitized image of a **Fine Needle Aspirate (FNA)** of a breast mass. They describe characteristics of the cell nuclei present in the image.

- **Total Records:** 569
- **Total Columns in Raw File:** 32 (`id`, `diagnosis`, and 30 numeric diagnostic features)
- **Target Variable (`diagnosis`):**
  - `B` — **Benign** (non-cancerous): 357 records
  - `M` — **Malignant** (cancerous): 212 records
- **Ten Real-Valued Base Features** (each recorded with `mean`, standard error `se`, and `worst` / largest value, giving 30 features):
  1. `radius` — mean of distances from center to points on the perimeter
  2. `texture` — standard deviation of gray-scale values
  3. `perimeter` — nuclear perimeter
  4. `area` — nuclear area
  5. `smoothness` — local variation in radius lengths
  6. `compactness` — `(perimeter^2 / area) - 1.0`
  7. `concavity` — severity of concave portions of the contour
  8. `concave_points` — number of concave portions of the contour
  9. `symmetry` — nuclear symmetry
  10. `fractal_dimension` — `"coastline approximation" - 1`

## Local Storage

The original downloaded files are stored inside `dataset/raw/`:
- `dataset/raw/wdbc.data` — original UCI raw data file (no header)
- `dataset/raw/wdbc.names` — original UCI dataset documentation file
- `dataset/raw/wdbc_raw.csv` — headered CSV mirror generated from `wdbc.data`
