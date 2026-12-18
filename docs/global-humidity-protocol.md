# Global moisture experiment (2026-12-14)

This separate experiment extends the GLOBAL 1991-2020 temperature/rainfall
baseline with monthly atmospheric moisture. The original global run and all
Australian runs are preserved. No neural network or GPU is required.

## Acquisition and physical meaning

Request ERA5-Land `2m_dewpoint_temperature`, monthly averaged reanalysis,
all twelve months, 00:00, 1991-2020, with NO area restriction. Process native
0.1-degree data in yearly files, reading one month at a time and using the
original 5x5 aggregation with trimmed edges. Require exact baseline cell
coordinates, kelvin source units and all twelve calendar months. Retain native
NetCDF files alongside validated compressed aggregates and SHA-256 receipts.
Resume saved CDS jobs rather than create duplicates.

Use the archived yearly temperature and precipitation on the original cell IDs.
Retain only cells complete across all variables, months and years; report any
exclusions and apply the same mask to every representation. The new dew point
comes from a later CDS retrieval than the archived temperature/rainfall, so
possible archive-version differences remain a limitation.

For each year/month and coarsened cell, compute saturation vapour pressure
`e(T) = 0.6108 exp(17.27 T/(T+237.3))` in kPa, approximate RH as
`100 e(Td)/e(T)`, and approximate VPD as `e(T)-e(Td)`. These FAO-56
equations use saturation over liquid water, including below freezing. They are
approximations computed FROM monthly spatial means, NOT mean hourly RH/VPD or
daily extremes. Report supersaturation/negative VPD; do not silently clip.

Formula reference: https://www.fao.org/4/x0490e/x0490e07.htm (eq. 11 and 14).
ECMWF near-surface RH convention (water-reference saturation):
https://confluence.ecmwf.int/spaces/CKB/pages/76414402/ERA5%2Bdata%2Bdocumentation
Dataset: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land-monthly-means

## Classical comparison fixed before external evaluation

Compare 24 monthly T/log1p(P) coordinates against two separate 36-coordinate
ablations: baseline plus approximate RH; baseline plus signed-log1p(VPD).
Do not concatenate RH and VPD into one redundant moisture block. Area-weight
standardization; fit PCA on an area-proportional training bootstrap, retaining
99% variance. Record added-family weighting as a design choice, not proof that
any improvement must come only from information content.

Methods: K-means, diagonal GMM, full GMM; K=2-15. Apply the same computation
budget to all representations: main n_init=5, five area bootstraps with
n_init=3. Refit scaler and PCA within every resample. Require bootstrap ARI
>=0.75 and minimum area >=1%; choose maximum own-space silhouette, breaking
ties by lower Davies-Bouldin then lower K. If none passes, explicitly display
diagnostic only. Capture fitting warnings and failures. No external score is
used to select representations, methods, K or weights.

Use a fixed unique area-biased 2,000-cell metric sample. PCA/GMM training
bootstrap at most 30,000 cells and stability bootstrap at most 15,000. These
budgets differ from the historical run: use the REFRESHED baseline as the
controlled comparator. Report all K and matched-method/K candidates. A common
physical silhouette in area-standardized T/log1p(P)/approximate-RH geometry
allows same-geometry comparisons; own-space silhouette is not comparable
across representations.

For each internally selected method, refit preprocessing/model on five
geographic-block training subsets (10-degree blocks). Separately fit 1991-2005,
apply that frozen transform/model to 2006-2020, and compare with an independent
late-period fit. Report temporal transfer and refit ARI separately; prior
development exposure precludes an untouched confirmatory claim. Spatial and
temporal diagnostics do not retroactively alter the fixed selection rule.

Freeze source, matched series, candidate models and metrics before sampling
Köppen. Report subclasses and five major groups, ordinary and area-weighted
metrics. Preserve every existing frozen experiment and its source hashes.

## Commands

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  .venv/bin/python -m climate_unsupervised.global_humidity all
```

Individual commands are `download`, `prepare`, `fit`, and `evaluate`.
Outputs live only under `runs/global-humidity/`. The package's original CLI
and frozen source modules are not modified. Use a new output root to change
an already frozen experiment.
