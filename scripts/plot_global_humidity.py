"""Render frozen K-means comparisons with physical legends, without reselection."""
import argparse
import csv
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
from scipy.optimize import linear_sum_assignment

from climate_unsupervised.artifacts import manifest, verify_manifest_inputs, write_json
from climate_unsupervised.config import config_hash, load_config, project_path, run_path
from climate_unsupervised.preprocess import normalize_longitude


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--matched-k', type=int, help='Display existing candidates at fixed K; diagnostic only')
args = parser.parse_args()
config = load_config(project_path('configs', 'global-humidity.yaml'))
root = run_path(config)
frozen_path = root/'results/manifests/frozen-humidity.json'
frozen = json.loads(frozen_path.read_text())
verify_manifest_inputs(frozen)
summary = json.loads((root/'results/metrics/experiment.json').read_text())
series_path = root/'data/processed/monthly_series.npz'
with np.load(series_path) as d:
    lat, lon, weights = d['latitude'], d['longitude'], d['area_weights'].astype(float)
    physical = {}
    for key in ['temperature_c', 'relative_humidity_pct_approx', 'vpd_kpa_approx']:
        physical[key] = d[key].mean(axis=(0, 1), dtype=np.float64)
    physical['annual_precipitation_mm'] = d['precipitation_mm'].mean(axis=0, dtype=np.float64).sum(axis=0)
grid_source = project_path('data', 'interim', 'era5_land_1991_0p5.npz')
with np.load(grid_source) as d:
    yy, xx = np.sort(d['latitude']), np.sort(normalize_longitude(d['longitude']))
iy, ix = np.searchsorted(yy, lat), np.searchsorted(xx, lon)
if not (np.array_equal(yy[iy], lat) and np.array_equal(xx[ix], lon)):
    raise ValueError('Map coordinates differ from original grid')
edges_x, edges_y = np.r_[xx-.25, xx[-1]+.25], np.r_[yy-.25, yy[-1]+.25]
names = ['baseline', 'relative_humidity', 'vpd']
titles = ['Temperature + rainfall', 'Temperature + rainfall + approximate RH',
          'Temperature + rainfall + approximate VPD']
models, inputs = {}, [frozen_path, series_path, grid_source, Path(__file__)]
for name in names:
    chosen = summary['runs'][name]['selected']['kmeans']
    k = args.matched_k if args.matched_k is not None else chosen['k']
    path = root/f'results/models/{name}-kmeans-k{k}.joblib'
    models[name] = joblib.load(path)['labels']
    inputs.append(path)
reference = models['baseline']
palette = plt.get_cmap('tab20').colors
colours = ListedColormap([palette[i] for i in [*range(0, 20, 2), *range(1, 20, 2)]])
norm = BoundaryNorm(np.arange(-.5, 20.5), 20)
rows = []
figure, axes = plt.subplots(3, 1, figsize=(15, 14))
figure.subplots_adjust(left=.06, right=.72, top=.94, bottom=.15, hspace=.32)
for ax, name, title in zip(axes, names, titles):
    labels = models[name]
    unique = np.unique(labels)
    table = np.zeros((len(np.unique(reference)), len(unique)))
    for a in range(table.shape[0]):
        for j, b in enumerate(unique):
            table[a, j] = weights[(reference == a) & (labels == b)].sum()
    a, b = linear_sum_assignment(-table)
    mapping = {int(unique[j]): int(i) for i, j in zip(a, b)}
    next_colour = table.shape[0]
    for c in unique:
        if int(c) not in mapping:
            mapping[int(c)] = next_colour
            next_colour += 1
    grid = np.full((len(yy), len(xx)), np.nan)
    grid[iy, ix] = [mapping[int(c)] for c in labels]
    ax.set_facecolor('#edf3f7')
    ax.pcolormesh(edges_x, edges_y, np.ma.masked_invalid(grid), cmap=colours, norm=norm,
                  shading='flat', rasterized=True)
    status = summary['runs'][name]['selected']['kmeans']['status']
    diagnostic = ' | fixed-K diagnostic' if args.matched_k is not None else (' | diagnostic only' if status != 'supported' else '')
    ax.set(xlim=(-180, 180), ylim=(-90, 90), xlabel='Longitude', ylabel='Latitude',
           title=f'{title} | K-means, K={len(unique)}{diagnostic}')
    ax.set_aspect('equal')
    ax.set_xticks(np.arange(-180, 181, 60))
    ax.set_yticks(np.arange(-60, 61, 30))
    ax.grid(alpha=.15, linewidth=.5)
    handles = []
    for c in unique:
        mask = labels == c
        row = dict(representation=name, cluster=int(c), area_pct=100*weights[mask].sum()/weights.sum())
        row.update({key: float(np.average(value[mask], weights=weights[mask])) for key, value in physical.items()})
        rows.append(row)
        handles.append(Patch(facecolor=colours(mapping[int(c)]),
            label=f'C{c}: {row["area_pct"]:.1f}% land\n'
                  f'{row["temperature_c"]:.1f} °C | {row["annual_precipitation_mm"]:.0f} mm/yr | '
                  f'RH {row["relative_humidity_pct_approx"]:.0f}%'))
    ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.01, .5),
              fontsize=8, frameon=False, title='Area-weighted physical profiles', title_fontsize=9)
figure.suptitle('Global climate partitions | ERA5-Land 1991–2020' +
               (f' | fixed K={args.matched_k} diagnostic' if args.matched_k is not None else ''),
               fontsize=16, fontweight='bold')
figure.text(.06, .035, '94,206 matched land cells at 0.5°. Models fitted without Köppen labels.\n'
             'Colours matched to baseline by land-area overlap for display; this does not establish identical climate types.\n'
             'RH and VPD are monthly-mean-input approximations. Physical values are area-weighted; T averages monthly means.\n' +
             ('Fixed-K candidates are diagnostic; original internally selected models are unchanged.' if args.matched_k is not None else
              'Models use the frozen internal selection rule; these are experimental partitions.'),
             fontsize=9)
stem = f'kmeans-matched-k{args.matched_k}' if args.matched_k is not None else 'kmeans'
output = root/f'results/figures/{stem}-physical-comparison.png'
output.parent.mkdir(parents=True, exist_ok=True)
figure.savefig(output, dpi=170)
plt.close(figure)
profile_path = root/f'results/metrics/{stem}-physical-profiles.csv'
with profile_path.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
verify_manifest_inputs(frozen)
write_json(root/f'results/manifests/{stem}-physical-maps.json',
           manifest('frozen-global-humidity-physical-maps', config_hash(config), inputs,
                    outputs={str(p.relative_to(project_path())): __import__('hashlib').sha256(p.read_bytes()).hexdigest()
                             for p in [output, profile_path]}, changes_to_frozen_selection=False,
                    display='fixed_K_diagnostic' if args.matched_k is not None else 'internally_selected'))
print(output)
