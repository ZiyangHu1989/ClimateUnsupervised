# ClimateUnsupervised

Unsupervised discovery of global climate patterns from ERA5-Land. We study how
input variables, feature representations and clustering algorithms affect the
physical meaning and reproducibility of climate regions, without using location
or existing climate labels as model inputs.

**Main finding:** adding relevant climate information can help, while increasing
model complexity alone does not guarantee better results. Humidity improves our
global K-means baseline, but stability, reference agreement and interpretability
must be assessed together.

## Project progression

1. **Global baseline.** Built 1991–2020 monthly temperature/rainfall climatologies
   on a 0.5° land grid, then compared area-aware PCA, K-means and Gaussian mixture
   models (GMM). Established bootstrap, geographic and temporal checks, with
   Köppen–Geiger climate classes reserved for descriptive external evaluation.
2. **Australian investigations.** Explored regional clustering, multiple cluster
   resolutions, and seasonal, physical-summary and variability features. The
   repository includes these classical workflows and their configurations.
3. **Deep-learning investigations — separate local studies.** Compared CNN
   autoencoders, Deep Embedded Clustering (DEC), time/frequency contrastive learning
   and prototype learning. Some representations improved individual metrics, but
   complex models did not consistently outperform strong classical comparisons;
   stability and transfer across periods or regions remained difficult. These
   regional studies use different datasets and evaluation settings, so their
   scores are not a direct ranking against the global humidity experiment.
   Their deep-learning implementations and reports are not included here.
4. **Global humidity experiment.** Added dew-point temperature and compared the
   same 94,206 land cells with temperature/rainfall alone, plus relative humidity
   (RH), or plus vapour pressure deficit (VPD). K-means and diagonal/full-covariance
   GMM receive matched search budgets. VPD is our humidity representation for
   follow-up work; RH remains a useful comparison.
5. **Multi-feature follow-up — separate local study.** Completed pressure,
   radiation, wind and combined-input controls, including feature-family weighting
   comparisons. Radiation showed promise, while adding every variable did not
   consistently improve results. Weighting and algorithm choice changed the
   tradeoff between reference agreement and stability. This implementation and
   its generated results are not included in this repository.

## Global humidity method and results

The baseline contains 24 inputs: twelve monthly temperatures and twelve monthly
rainfall totals. Each humidity variant adds twelve monthly values, giving 36
inputs. RH and VPD are tested separately, rather than combined redundantly.

- **Align and derive:** aggregate native 0.1° dew point to the baseline grid and
  match cells, years and months exactly. Derive RH/VPD from temperature and dew
  point for each year/month before averaging across the 30 years.
- **Transform and cluster:** apply log1p to rainfall and signed log1p to VPD,
  standardize with land-area weights, and retain 99% PCA variance. Fit K-means
  with area weights; PCA and GMM use area-proportional samples.
- **Validate and select:** search K=2–15, refitting preprocessing within bootstrap
  and geographic resamples. Apply stability and minimum-cluster-area safeguards,
  then select by internal silhouette. Check transfer and independent refits
  between 1991–2005 and 2006–2020.
- **Freeze and evaluate:** record source/input hashes and selected models before
  reading Köppen labels. Report ordinary and area-weighted agreement; external
  scores do not choose models or cluster counts.

**Fixed K=6, K-means:** this comparison holds cluster count constant.

| Inputs | Bootstrap stability ARI | Köppen subclass ARI |
|---|---:|---:|
| Temperature + rainfall | 0.837 | 0.495 |
| + RH | 0.968 | 0.528 |
| + VPD | 0.981 | 0.516 |

VPD gives the strongest bootstrap stability; RH gives the highest reference
agreement at this resolution. With independently selected K, VPD selects K=7
(reference ARI 0.557), versus baseline K=6 (0.495). That comparison also changes
cluster count. The humidity experiment's refreshed baseline provides the fair
comparator; the older baseline workflow uses larger sampling budgets.

## Getting started

Use Python 3.10+ from the repository root:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
pytest
```

Tests use synthetic data and need no CDS credentials. Full acquisition requires
a Copernicus CDS account, accepted ERA5-Land terms and `~/.cdsapirc` credentials.
The classical workflows run on CPU; a GPU is unnecessary.

Follow the [reproduction guide](docs/global-humidity-reproduction.md) for baseline
acquisition, a fresh output directory, humidity fitting and plotting. See the
[humidity protocol](docs/global-humidity-protocol.md) and
[research protocol](research_protocol.md) for evaluation rules.

Code lives in `src/climate_unsupervised/`, experiment settings in `configs/`,
helper scripts in `scripts/`, and synthetic tests in `tests/`. The
[feature catalogue](docs/climate-feature-catalogue.md) documents the regional
feature investigation. Downloads and newly generated models, metrics, manifests
and figures stay local and are excluded from new Git additions.

## Limitations and next steps

Monthly-mean RH/VPD approximations miss hourly variability and extremes. VPD
partly depends on temperature, and adding a feature family also changes relative
weighting. Cluster count and weighting affect boundaries; stronger Köppen
agreement alone does not establish a better physical partition. Temporal checks
have development exposure and are not untouched confirmation tests.

Next steps are controlled feature-family additions, weighting sensitivity,
finer-time-resolution humidity, and stronger independent geographic/temporal
validation before assigning climate-type names to experimental clusters.
