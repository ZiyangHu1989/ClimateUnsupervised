"""Post-freeze fixed-K diagnostic; K comes from the baseline, not external scores."""
import json
from pathlib import Path

import joblib
import numpy as np

from climate_unsupervised.artifacts import manifest, verify_manifest_inputs, write_json
from climate_unsupervised.config import config_hash, load_config, project_path, run_path
from climate_unsupervised.evaluate import _scores, koppen_primary_groups, sample_raster

config = load_config(project_path('configs', 'global-humidity.yaml'))
root = run_path(config)
frozen_path = root/'results/manifests/frozen-humidity.json'
frozen = json.loads(frozen_path.read_text())
verify_manifest_inputs(frozen)
summary = json.loads((root/'results/metrics/experiment.json').read_text())
k = summary['runs']['baseline']['selected']['kmeans']['k']
series_path = root/'data/processed/monthly_series.npz'
with np.load(series_path) as data:
    lat, lon, weights = data['latitude'], data['longitude'], data['area_weights']
reference_path = project_path('data', 'external', 'koppen_geiger_1991_2020.tif')
reference, valid = sample_raster(reference_path, lon, lat)
primary = koppen_primary_groups(reference)
valid &= primary >= 0
rows, inputs = {}, [frozen_path, series_path, reference_path, Path(__file__)]
for name in ['baseline', 'relative_humidity', 'vpd']:
    model_path = root/f'results/models/{name}-kmeans-k{k}.joblib'
    labels = joblib.load(model_path)['labels']
    row = next(r for r in summary['runs'][name]['candidates'] if r['method'] == 'kmeans' and r['k'] == k)
    rows[name] = dict(k=k, bootstrap_ari=row['bootstrap_ari'], minimum_area=row['minimum_area'],
        common_physical_silhouette=row['common_physical_silhouette'],
        subclasses=_scores(labels[valid], reference[valid], weights[valid]),
        primary=_scores(labels[valid], primary[valid], weights[valid]))
    inputs.append(model_path)
output = root/f'results/metrics/matched-k{k}.json'
write_json(output, dict(results=rows, diagnostic_only=True, models_refitted=False,
                       k_rule='Frozen baseline internally selected K; specified before inspecting these external scores',
                       valid_cells=int(valid.sum())))
verify_manifest_inputs(frozen)
report = root/'results/humidity-report.md'
text = report.read_text().split('\n## Matched-resolution diagnostic')[0]
lines = ['', '## Matched-resolution diagnostic', '',
         f'Existing K-means candidates at K={k}, matching the baseline selected before external evaluation. '
         'This does not change the frozen selections. Only bootstrap stability is available at this fixed K; '
         'the main table provides spatial/temporal diagnostics at each representation\'s selected K.', '',
         '| Representation | K | Bootstrap ARI | Common silhouette | Köppen subclass ARI | Area subclass ARI |',
         '|---|---:|---:|---:|---:|---:|']
for name, row in rows.items():
    scores = row['subclasses']
    lines.append(f'| {name} | {k} | {row["bootstrap_ari"]:.3f} | {row["common_physical_silhouette"]:.3f} | '
                 f'{scores["unweighted"]["ari"]:.3f} | {scores["area_weighted"]["ari"]:.3f} |')
lines += ['', '[Selected K-means maps with physical legends](figures/kmeans-physical-comparison.png)', '',
          f'[Fixed-K={k} diagnostic maps](figures/kmeans-matched-k{k}-physical-comparison.png)', '']
report.write_text(text + '\n'.join(lines))
write_json(root/f'results/manifests/matched-k{k}.json',
           manifest('post-freeze-matched-K-diagnostic', config_hash(config), [*inputs, output],
                    changes_to_selection=False, external_labels_used_for_selection=False))
print(json.dumps({name: dict(bootstrap=r['bootstrap_ari'], ari=r['subclasses']['unweighted']['ari'],
                           area_ari=r['subclasses']['area_weighted']['ari']) for name, r in rows.items()}, indent=2))
