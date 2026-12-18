"""Paired, CPU-only global moisture ablation; no external labels during fitting."""
from __future__ import annotations

import json
import warnings
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .artifacts import manifest, verify_manifest_inputs, write_json
from .config import config_hash, project_path, run_path
from .modeling import area_resample, area_sample, normalize_labels, spatial_block_folds


def representation(series, name, years=None):
    idx = slice(None) if years is None else years
    t = series['temperature_c'][idx].mean(axis=0).T.astype(float)
    p = series['precipitation_mm'][idx].mean(axis=0).T.astype(float)
    base = np.concatenate([t, np.log1p(p)], axis=1)
    if name == 'baseline':
        return base
    key = {'relative_humidity': 'relative_humidity_pct_approx', 'vpd': 'vpd_kpa_approx'}[name]
    moisture = series[key][idx].mean(axis=0).T.astype(float)
    if name == 'vpd':
        moisture = np.sign(moisture) * np.log1p(np.abs(moisture))
    return np.concatenate([base, moisture], axis=1)


def geometry(values, weights, pool, seed, settings, resampled=False):
    """Fit scaler and PCA anew using ONLY this training sample."""
    train_weights = np.ones(len(pool)) if resampled else weights[pool]
    scaler = StandardScaler().fit(values[pool], sample_weight=train_weights)
    scaled = scaler.transform(values)
    fit_pool = pool if resampled else pool[area_resample(train_weights,
                                min(len(pool), settings['training_sample_max']), seed)]
    pca = PCA(n_components=settings['pca_variance'], svd_solver='full').fit(scaled[fit_pool])
    return (scaler, pca), pca.transform(scaled).astype(np.float32)


def apply_geometry(transform, values):
    scaler, pca = transform
    return pca.transform(scaler.transform(values)).astype(np.float32)


def train(method, k, values, weights, pool, seed, settings, n_init, resampled=False):
    if method == 'kmeans':
        model = KMeans(n_clusters=k, n_init=n_init, random_state=seed, max_iter=500)
        model.fit(values[pool], sample_weight=None if resampled else weights[pool])
    else:
        covariance = {'gmm_diag': 'diag', 'gmm_full': 'full'}[method]
        idx = pool if resampled else pool[area_resample(weights[pool],
                                    min(len(pool), settings['training_sample_max']), seed)]
        model = GaussianMixture(n_components=k, covariance_type=covariance,
                                n_init=n_init, random_state=seed, max_iter=500, reg_covar=1e-6)
        model.fit(values[idx])
        if not model.converged_:
            raise ValueError('GMM did not converge')
    labels = model.predict(values)
    if len(np.unique(labels)) != k:
        raise ValueError('Candidate collapsed below requested K')
    return model, labels


def stability(labels):
    return float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(labels, 2)]))


def select(rows, method, settings):
    candidates = [r for r in rows if r['method'] == method and 'error' not in r]
    eligible = [r for r in candidates if r['bootstrap_ari'] >= settings['minimum_bootstrap_ari']
                and r['minimum_area'] >= settings['minimum_cluster_area']]
    if not candidates:
        return None
    chosen = max(eligible or candidates, key=lambda r: (r['silhouette'], -r['davies_bouldin'], -r['k']))
    return dict(chosen, status='supported' if eligible else 'diagnostic_only')


def fit(config):
    settings = config['experiment']
    feature_path = run_path(config, 'data', 'processed', 'monthly_series.npz')
    preparation = run_path(config, 'results', 'manifests', 'prepare.json')
    verify_manifest_inputs(json.loads(preparation.read_text()))
    frozen = run_path(config, 'results', 'manifests', 'frozen-humidity.json')
    sources = [Path(__file__), Path(__file__).with_name('global_humidity.py')]
    provenance = manifest('humidity-inputs', config_hash(config), [feature_path, preparation, *sources])
    fingerprint = {key: provenance[key] for key in ('inputs', 'config_sha256')}
    if frozen.exists():
        payload = json.loads(frozen.read_text())
        verify_manifest_inputs(payload)
        if payload['fingerprint'] != fingerprint:
            raise RuntimeError('Frozen run differs; use a NEW output directory')
        return run_path(config, 'results', 'metrics', 'experiment.json')
    with np.load(feature_path) as d:
        series = {key: d[key].copy() for key in d.files}
    w, lat, lon = series['area_weights'].astype(float), series['latitude'], series['longitude']
    seed = config['project']['random_seed']
    full_pool = np.arange(len(w))
    metric = area_sample(w, settings['metric_sample_max'], seed + 1)
    folds = spatial_block_folds(lat, lon, settings['spatial_block_degrees'], settings['spatial_folds'])
    results, frozen_inputs = {}, [feature_path, preparation, *sources]
    # Full-record transforms are exploratory. Temporal diagnostics below fit A only.
    common_raw = representation(series, 'relative_humidity')
    common_scaler = StandardScaler().fit(common_raw, sample_weight=w)
    common = common_scaler.transform(common_raw)[metric]
    for name in settings['representations']:
        raw = representation(series, name)
        transform, values = geometry(raw, w, full_pool, seed, settings)
        transform_path = run_path(config, 'results', 'models', f'{name}-transform.joblib')
        transform_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(transform, transform_path)
        frozen_inputs.append(transform_path)
        trials = []
        for repeat_seed in settings['seeds']:
            pool = area_resample(w, min(len(w), settings['stability_sample_max']), 1000 + repeat_seed)
            _, x = geometry(raw, w, pool, repeat_seed, settings, True)
            trials.append((pool, x, repeat_seed))
        rows = []
        for method in settings['methods']:
            for k in settings['k_values']:
                path = run_path(config, 'results', 'metrics', f'{name}-{method}-k{k}.json')
                model_path = run_path(config, 'results', 'models', f'{name}-{method}-k{k}.joblib')
                if path.exists():
                    cached = json.loads(path.read_text())
                    if cached['fingerprint'] != fingerprint:
                        raise RuntimeError('Stale candidate checkpoint; use a new run directory')
                    row = cached['row']
                    if 'error' not in row and not model_path.exists():
                        raise RuntimeError('Checkpoint is missing its model artifact')
                else:
                    row = dict(method=method, k=k)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        try:
                            model, labels = train(method, k, values, w, full_pool, seed,
                                                   settings, settings['n_init'])
                            predictions = [train(method, k, x, w, pool, s, settings,
                                           settings['stability_n_init'], True)[1][metric]
                                           for pool, x, s in trials]
                            shares = [float(w[labels == c].sum() / w.sum()) for c in np.unique(labels)]
                            row.update(silhouette=float(silhouette_score(values[metric], labels[metric])),
                                       common_physical_silhouette=float(silhouette_score(common, labels[metric])),
                                       davies_bouldin=float(davies_bouldin_score(values[metric], labels[metric])),
                                       bootstrap_ari=stability(predictions), minimum_area=min(shares), area_shares=shares)
                            labels, mapping = normalize_labels(labels, w)
                            joblib.dump(dict(model=model, labels=labels, mapping=mapping), model_path)
                        except ValueError as exc:
                            row['error'] = str(exc)
                        row['warnings'] = sorted({str(item.message) for item in caught})
                    write_json(path, dict(fingerprint=fingerprint, row=row))
                rows.append(row)
                frozen_inputs.append(path)
                if model_path.exists():
                    frozen_inputs.append(model_path)
                print(f'humidity_candidate representation={name} method={method} k={k} error={row.get("error", "none")}', flush=True)
        selected = {}
        for method in settings['methods']:
            chosen = select(rows, method, settings)
            if chosen is None:
                selected[method] = dict(status='all_candidates_failed')
                continue
            k = chosen['k']
            # Refit ALL preprocessing and model for each geographic fold.
            spatial = []
            for fold in range(settings['spatial_folds']):
                pool = np.flatnonzero(folds != fold)
                _, x = geometry(raw, w, pool, seed + fold, settings)
                _, labels = train(method, k, x, w, pool, seed + fold, settings, settings['stability_n_init'])
                spatial.append(labels[metric])
            chosen['spatial_ari'] = stability(spatial)
            # Two non-overlapping 15-year periods; no full-record preprocessing.
            split = len(series['years']) // 2
            early = representation(series, name, slice(0, split))
            late = representation(series, name, slice(split, None))
            early_transform, a = geometry(early, w, full_pool, seed, settings)
            _, b = geometry(late, w, full_pool, seed, settings)
            ma, la = train(method, k, a, w, full_pool, seed, settings, settings['n_init'])
            _, lb = train(method, k, b, w, full_pool, seed, settings, settings['n_init'])
            transfer = ma.predict(apply_geometry(early_transform, late))
            chosen['temporal_transfer_ari'] = float(adjusted_rand_score(la[metric], transfer[metric]))
            chosen['temporal_refit_ari'] = float(adjusted_rand_score(la[metric], lb[metric]))
            chosen['temporal_status'] = 'development_diagnostic_not_unseen_confirmation'
            chosen['pca_components'] = int(transform[1].n_components_)
            selected[method] = chosen
            print(f'humidity_selected representation={name} method={method} k={k}', flush=True)
        results[name] = dict(candidates=rows, selected=selected)
    summary = run_path(config, 'results', 'metrics', 'experiment.json')
    write_json(summary, dict(runs=results, fingerprint=fingerprint, external_labels_used=False,
               common_geometry='Area-standardized monthly T, log1p(P), approximate RH; identical cells/sample for every candidate',
               stability_sampling='ARI on fixed unique area-biased sample; scaler/PCA refitted in each resample',
               temporal_periods=[[int(series['years'][0]), int(series['years'][split-1])],
                                 [int(series['years'][split]), int(series['years'][-1])]]))
    write_json(frozen, manifest('freeze-global-humidity', config_hash(config), [*frozen_inputs, summary],
                                fingerprint=fingerprint, external_labels_used=False), overwrite=False)
    return summary


def evaluate(config):
    from .evaluate import _scores, koppen_primary_groups, sample_raster
    frozen_path = run_path(config, 'results', 'manifests', 'frozen-humidity.json')
    frozen = json.loads(frozen_path.read_text())
    if frozen['config_sha256'] != config_hash(config):
        raise RuntimeError('Configuration differs from frozen run')
    verify_manifest_inputs(frozen)
    summary_path = run_path(config, 'results', 'metrics', 'experiment.json')
    results = json.loads(summary_path.read_text())
    with np.load(run_path(config, 'data', 'processed', 'monthly_series.npz')) as d:
        lat, lon, weights = d['latitude'], d['longitude'], d['area_weights']
    reference_path = project_path('data', 'external', 'koppen_geiger_1991_2020.tif')
    reference, valid = sample_raster(reference_path, lon, lat)
    primary = koppen_primary_groups(reference)
    valid &= primary >= 0
    external = {}
    for rep, run in results['runs'].items():
        for method, chosen in run['selected'].items():
            if 'k' not in chosen:
                continue
            artifact = joblib.load(run_path(config, 'results', 'models', f'{rep}-{method}-k{chosen["k"]}.joblib'))
            labels = artifact['labels']
            external[f'{rep}-{method}'] = dict(
                subclasses=_scores(labels[valid], reference[valid], weights[valid]),
                primary=_scores(labels[valid], primary[valid], weights[valid]))
    external_path = run_path(config, 'results', 'metrics', 'external.json')
    write_json(external_path, dict(valid_cells=int(valid.sum()), total_cells=len(valid),
                                  selection='Frozen before reference access; descriptive development benchmark', results=external))
    report = make_report(config, results, external, lat, lon)
    verify_manifest_inputs(frozen)
    write_json(run_path(config, 'results', 'manifests', 'evaluate-humidity.json'),
               manifest('evaluate-global-humidity', config_hash(config), [frozen_path, reference_path, external_path], report=str(report)))
    return report


def make_report(config, results, external, lat, lon):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    audit = json.loads(run_path(config, 'results', 'manifests', 'prepare.json').read_text())
    lines = ['# Global monthly humidity: classical clustering experiment', '',
             f'1991-2020; {audit["retained_cells"]:,} matched global land cells. Original experiments preserved.', '',
             '## Frozen internally selected results', '',
             'Bootstrap and spatial ARI use a fixed unique area-biased sample. Both stages refit scaling and PCA. '
             'Temporal transfer uses one model fitted on 1991-2005; refit compares independent period fits. '
             'These periods have development exposure and are not a confirmatory holdout.', '',
             '| Representation | Method | K | PCA | Status | Bootstrap | Spatial | Transfer | Refit | Common silhouette | Köppen subclass ARI / area ARI |',
             '|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|']
    available = [(rep, method, selected) for rep, run in results['runs'].items()
                 for method, selected in run['selected'].items() if 'k' in selected]
    fig, axes = plt.subplots(len(results['runs']), len(config['experiment']['methods']),
                             figsize=(16, 3.5 * len(results['runs'])), squeeze=False)
    for rep, method, chosen in available:
        key = f'{rep}-{method}'
        ext = external[key]['subclasses']
        lines.append(f'| {rep} | {method} | {chosen["k"]} | {chosen["pca_components"]} | {chosen["status"]} | '
                     f'{chosen["bootstrap_ari"]:.3f} | {chosen["spatial_ari"]:.3f} | {chosen["temporal_transfer_ari"]:.3f} | '
                     f'{chosen["temporal_refit_ari"]:.3f} | {chosen["common_physical_silhouette"]:.3f} | '
                     f'{ext["unweighted"]["ari"]:.3f} / {ext["area_weighted"]["ari"]:.3f} |')
        ax = axes[list(results['runs']).index(rep), config['experiment']['methods'].index(method)]
        labels = joblib.load(run_path(config, 'results', 'models', f'{rep}-{method}-k{chosen["k"]}.joblib'))['labels']
        ax.scatter(lon, lat, c=labels, s=0.2, cmap='tab20', rasterized=True)
        ax.set(xlim=(-180, 180), ylim=(-90, 90), title=f'{rep}, {method}, K={chosen["k"]}', xlabel='Longitude', ylabel='Latitude')
    figure = run_path(config, 'results', 'figures', 'classification-comparison.png')
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(figure, dpi=160)
    plt.close(fig)
    lines += ['', '![Global comparison](figures/classification-comparison.png)', '', '## Interpretation boundaries', '',
              '- A higher external score or larger K is not a selection objective.',
              '- Colours identify local cluster IDs in each panel; the same colour across panels does not establish physical correspondence.',
              '- Own-space silhouettes across representations are not directly comparable; the common physical geometry includes approximate RH for all candidates.',
              '- Added RH and VPD are separate ablations, not concatenated redundant moisture features. Each monthly column is area-standardized.',
              '- Relative weighting of the two original families changes when a third family is added. No weighting was optimized against external labels.',
              '- Nonlinear moisture formulas are applied to each year/month before climatological averaging. Monthly and spatial averaging bias remains.',
              '- Saturation is referenced to liquid water even below freezing. These monthly RH/VPD approximations are not hourly means or extremes; no values were clipped.',
              '- New dew point and archived temperature were retrieved on different dates; archive revisions are not ruled out.',
              f'- RH range {audit["rh_range_pct"]}; VPD range {audit["vpd_range_kpa"]} kPa; excluded cells: {audit["excluded_cells"]}.',
              '- See metrics/experiment.json for every candidate, warning and failure, external.json for both Köppen levels and weighted metrics, and data-audit.json for coverage.',
              '', '## Reproduce', '', '```bash',
              'OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m climate_unsupervised.global_humidity all', '```', '']
    report = run_path(config, 'results', 'humidity-report.md')
    report.write_text('\n'.join(lines))
    return report
