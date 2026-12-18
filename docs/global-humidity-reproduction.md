# Reproduce the global humidity experiment

## Install and acquire the baseline

Run from the repository root. Python 3.10+ is supported; a virtual environment
keeps dependencies isolated. Numerical library versions and CDS archive revisions may affect a fresh run;
exact historical labels are not guaranteed.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
pytest
climate-unsupervised download-era5 --config configs/default.yaml
climate-unsupervised preprocess --config configs/default.yaml
climate-unsupervised download-koppen --config configs/default.yaml
```

The downloads require a Copernicus CDS account, acceptance of the ERA5-Land
terms, and credentials configured in `~/.cdsapirc`. Never commit this file.
The baseline downloads provide temperature/rainfall yearly 0.5-degree files
under `data/interim/` and preprocessing creates `data/processed/climate_features.npz`.
The Köppen raster is for post-freeze evaluation only.

## Use a fresh output folder

Generated data, models, metrics, figures and manifests are not included in this
code update. Use a fresh output root for each experiment to avoid collisions
with any previous local results. The scripts below read the same configuration.

```bash
python - <<'PYCONFIG'
from pathlib import Path
import yaml
path = Path('configs/global-humidity.yaml')
config = yaml.safe_load(path.read_text())
config['run']['output_root'] = 'runs/global-humidity-reproduction'
path.write_text(yaml.safe_dump(config, sort_keys=False))
PYCONFIG
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python -m climate_unsupervised.global_humidity all --config configs/global-humidity.yaml
python scripts/evaluate_global_humidity_matched.py
python scripts/plot_global_humidity.py
python scripts/plot_global_humidity.py --matched-k 6
```

`all` downloads global dew point, prepares aligned series, fits candidates,
freezes selections, and evaluates. Stages `download`, `prepare`, `fit`, and
`evaluate` can also be run separately. Default configuration retains native
dew-point files; set `era5.retain_native: false` before acquisition to remove
them after aggregation. Allow several GB of storage and substantial download
and CPU time. The synthetic tests do not require downloaded data or credentials.

## How humidity enters the model

Match temperature, rainfall and dew point by year, month and exact grid-cell ID.
Aggregate native dew point to the same 0.5-degree grid. For each year/month,
compute `es(T) = 0.6108 * exp(17.27*T/(T+237.3))` in kPa, then
`RH = 100*es(Td)/es(T)` and `VPD = es(T)-es(Td)`. Compute these before averaging
calendar months across the 30 years. RH and VPD are separate ablations.

The baseline has 24 columns (12 temperature, 12 rainfall); adding humidity gives
36. Transform rainfall with log1p, VPD with signed log1p, area-standardize columns,
and retain 99% PCA variance. Compare K-means, diagonal GMM and full GMM over
K=2–15, refitting preprocessing in bootstrap and spatial checks. Select internally
using stability/cluster-area safeguards and silhouette. Köppen scores never select
K or the humidity representation. Fixed K=6 comparisons separate cluster-count
effects from input changes; historical fixed-K evidence has bootstrap diagnostics,
not the full selected-model spatial/temporal diagnostics.

These RH/VPD values approximate humidity from monthly means. They do not
represent hourly means or extremes. VPD depends on temperature, weighting changes
when a family is added, and the two-period checks are development diagnostics.

## Generated outputs and integrity

The pipeline writes reports, candidate JSON metrics, physical-profile CSVs,
comparison maps and provenance manifests to the configured run directory.
These are generated locally and excluded from this code update, along with raw
data, trained models, download receipts, logs and machine inventory.

The humidity modules and plotting/evaluation scripts preserve the historical
experiment implementation. Shared baseline helpers retain the existing remote
optimizations, including vectorized label remapping and PCA/GMM efficiency
changes. Sampling and label remapping were checked against the historical
implementation. No new full experiment was run for publication.

A fresh run creates a manifest chain recording its own sources, inputs and
outputs. Keep this chain together locally; missing or changed inputs must fail
verification. Never replace hashes merely to bypass a verification failure.
Map colours matched by land-area overlap are display aids, not established
climate-type labels.
