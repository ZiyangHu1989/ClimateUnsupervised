import json

import numpy as np
import pytest
import xarray as xr

from climate_unsupervised import config as config_module
from climate_unsupervised.artifacts import manifest, verify_manifest_inputs, write_json
from climate_unsupervised.config import config_hash, load_config
from climate_unsupervised.global_humidity import aggregate_dewpoint, moisture_from_monthly_means, prepare
from climate_unsupervised.global_humidity_modeling import fit, geometry


def test_moisture_formula_and_supersaturation_are_auditable():
    rh, vpd = moisture_from_monthly_means(np.array([20., 10., 10.]), np.array([10., 10., 11.]))
    assert rh[0] == pytest.approx(52.5, abs=.1)
    assert vpd[0] == pytest.approx(1.11, abs=.01)
    assert rh[1] == pytest.approx(100)
    assert vpd[1] == pytest.approx(0)
    assert rh[2] > 100 and vpd[2] < 0  # Preserve, do not hide by clipping.


def test_native_aggregation_checks_calendar_units_and_exact_grid(tmp_path):
    lat, lon = np.arange(10) * -.1 + 90, np.arange(10) * .1
    times = np.arange('1991-01', '1992-01', dtype='datetime64[M]')
    values = np.arange(1200).reshape(12, 10, 10) * .001 + 270
    ds = xr.Dataset({'d2m': (('valid_time', 'latitude', 'longitude'), values, {'units': 'K'})},
                    coords={'valid_time': times, 'latitude': lat, 'longitude': lon})
    coarse = ds.d2m.coarsen(latitude=5, longitude=5).mean()
    ref = tmp_path/'baseline.npz'
    np.savez(ref, latitude=coarse.latitude.values.astype(np.float32), longitude=coarse.longitude.values.astype(np.float32))
    source, output = tmp_path/'source.nc', tmp_path/'out.npz'
    ds.to_netcdf(source)
    aggregate_dewpoint(source, 1991, ref, output)
    with np.load(output) as result:
        np.testing.assert_allclose(result['dewpoint_c'], coarse.values - 273.15, atol=3e-5)
    with pytest.raises(ValueError, match='Calendar mismatch'):
        aggregate_dewpoint(source, 1992, ref, output)
    np.savez(ref, latitude=coarse.latitude.values.astype(np.float32) + .01, longitude=coarse.longitude.values.astype(np.float32))
    with pytest.raises(ValueError, match='exactly match'):
        aggregate_dewpoint(source, 1991, ref, output)


def test_geometry_excludes_heldout_cells():
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(60, 24))
    raw[-1] += 1000
    transform, _ = geometry(raw, np.ones(60), np.arange(59), 42,
                            dict(training_sample_max=59, pca_variance=.99))
    np.testing.assert_allclose(transform[0].mean_, raw[:-1].mean(0))


def test_prepared_series_resume_does_not_rewrite_frozen_input(tmp_path, monkeypatch):
    config = dict(era5=dict(years=[1991, 2020]), run=dict(output_root='run'))
    monkeypatch.setattr(config_module, 'PROJECT_ROOT', tmp_path)
    target = tmp_path/'run/data/processed/monthly_series.npz'
    target.parent.mkdir(parents=True)
    target.write_bytes(b'unchanged cached series')
    write_json(tmp_path/'run/results/manifests/prepare.json',
               manifest('prepare', config_hash(config), [target]))
    assert prepare(config) == target
    target.write_bytes(b'tampered')
    with pytest.raises(RuntimeError, match='Frozen input'):
        prepare(config)


def test_small_global_benchmark_freezes_and_resumes(tmp_path, monkeypatch):
    config = load_config(config_module.PROJECT_ROOT/'configs/global-humidity.yaml')
    config['run']['output_root'] = 'run'
    config['experiment'].update(representations=['baseline', 'relative_humidity'], k_values=[2],
        methods=['kmeans', 'gmm_diag', 'gmm_full'], training_sample_max=70,
        stability_sample_max=60, metric_sample_max=60, seeds=[42, 43],
        n_init=1, stability_n_init=1, spatial_folds=2)
    monkeypatch.setattr(config_module, 'PROJECT_ROOT', tmp_path)
    root = tmp_path/'run'
    processed = root/'data/processed'
    processed.mkdir(parents=True)
    rng = np.random.default_rng(8)
    group = np.repeat([0, 1], 40)[None, None, :]
    temperature = 5 + group*20 + rng.normal(size=(4, 12, 80))
    rain = 30 + group*60 + rng.uniform(size=(4, 12, 80))
    dewpoint = temperature - (3 + group*6)
    rh, vpd = moisture_from_monthly_means(temperature, dewpoint)
    data = processed/'monthly_series.npz'
    np.savez_compressed(data, temperature_c=temperature, precipitation_mm=rain, dewpoint_c=dewpoint,
        relative_humidity_pct_approx=rh, vpd_kpa_approx=vpd, years=np.arange(1991, 1995),
        area_weights=np.ones(80), latitude=np.repeat(np.arange(-40, 40, 10), 10),
        longitude=np.tile(np.arange(0, 100, 10), 8))
    write_json(root/'results/manifests/prepare.json', manifest('prepare', config_hash(config), [data]))
    summary = fit(config)
    result = json.loads(summary.read_text())
    assert result['external_labels_used'] is False
    assert len(result['runs']) == 2
    assert all('temporal_transfer_ari' in selected
               for run in result['runs'].values() for selected in run['selected'].values())
    frozen = json.loads((root/'results/manifests/frozen-humidity.json').read_text())
    verify_manifest_inputs(frozen)
    monkeypatch.setattr('climate_unsupervised.global_humidity_modeling.train',
                        lambda *a, **kw: (_ for _ in ()).throw(AssertionError('Unexpected refit')))
    assert fit(config) == summary
    summary.write_text(summary.read_text() + ' ')
    with pytest.raises(RuntimeError, match='Frozen input'):
        fit(config)
