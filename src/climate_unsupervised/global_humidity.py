"""Isolated global monthly moisture acquisition and classical-clustering experiment.

Run with python -m climate_unsupervised.global_humidity --help.
The original global and Australian artifacts and source modules are not changed.
"""
from __future__ import annotations

import argparse
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import xarray as xr

from .artifacts import manifest, sha256_file, verify_manifest_inputs, write_json
from .config import config_hash, load_config, project_path, run_path
from .preprocess import normalize_longitude

NETCDF_LOCK = threading.Lock()


def moisture_from_monthly_means(temperature_c, dewpoint_c):
    """FAO-56 eq.11/14, saturation over liquid water; monthly approximations.

    Transform EACH year/month before averaging. These are not means of hourly
    RH/VPD. Preserve supersaturation/negative VPD for audit, never silently clip.
    """
    t, td = np.asarray(temperature_c, dtype=float), np.asarray(dewpoint_c, dtype=float)
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    ea = 0.6108 * np.exp(17.27 * td / (td + 237.3))
    return 100 * ea / es, es - ea


def aggregate_dewpoint(source: Path, year: int, reference: Path, output: Path):
    """Read one native month at a time, using the ORIGINAL 5x5 cell centres."""
    with np.load(reference) as old:
        ref_lat, ref_lon = old['latitude'].copy(), old['longitude'].copy()
    with NETCDF_LOCK, xr.open_dataset(source) as ds:
        name = next((v for v in ('d2m', '2m_dewpoint_temperature') if v in ds), None)
        if name is None:
            raise ValueError('CDS response has no dew-point field')
        da = ds[name].squeeze(drop=True)
        units = str(da.attrs.get('units', ''))
        if units.lower() not in ('k', 'kelvin'):
            raise ValueError(f'Expected dew point in kelvin; got {units!r}')
        time = next((v for v in ('valid_time', 'time', 'date') if v in da.dims), None)
        if time is None or da.sizes[time] != 12:
            raise ValueError('Expected exactly twelve monthly time steps')
        if not (np.array_equal(da[time].dt.year.values, np.repeat(year, 12))
                and np.array_equal(da[time].dt.month.values, np.arange(1, 13))):
            raise ValueError('Calendar mismatch: expected Jan-Dec of requested year')
        da = da.transpose(time, 'latitude', 'longitude')
        def centres(coord):
            arr = da[coord].values
            return arr[:len(arr)//5*5].reshape(-1, 5).mean(axis=1).astype(np.float32)
        lat, lon = centres('latitude'), centres('longitude')
        if not (np.array_equal(lat, ref_lat) and np.array_equal(lon, ref_lon)):
            raise ValueError('Dew-point grid does not exactly match the existing global grid')
        values = np.stack([da.isel({time: i}).coarsen(latitude=5, longitude=5, boundary='trim')
                           .mean(skipna=True).values.astype(np.float32) - np.float32(273.15)
                           for i in range(12)])
    finite = values[np.isfinite(values)]
    if not finite.size or finite.min() < -150 or finite.max() > 80:
        raise ValueError('Dew-point values failed physical/unit checks')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.npz.part')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, dewpoint_c=values, latitude=lat, longitude=lon)
    temporary.replace(output)
    return dict(source_units=units, units='degree_Celsius', shape=list(values.shape),
                minimum_c=float(finite.min()), maximum_c=float(finite.max()),
                finite_values=int(finite.size), exact_baseline_grid=True)


def download(config):
    from ecmwf.datastores import Client
    logging.getLogger('ecmwf').setLevel(logging.WARNING)
    e = config['era5']
    if (e['variables'] != ['2m_dewpoint_temperature']
            or e['source_resolution_degrees'] != 0.1 or e['target_resolution_degrees'] != 0.5):
        raise ValueError('This acquisition protocol requires native dew point and 5x5 aggregation')
    first, last = e['years']

    def one_year(year):
        target = run_path(config, 'data', 'interim', f'dewpoint_{year}_0p5.npz')
        receipt = run_path(config, 'results', 'manifests', f'download-{year}.json')
        if target.exists() and receipt.exists():
            verify_manifest_inputs(json.loads(receipt.read_text()))
            print(f'dewpoint_year_reused year={year}', flush=True)
            return target
        native = run_path(config, 'data', 'raw', f'dewpoint_{year}.nc')
        native.parent.mkdir(parents=True, exist_ok=True)
        request = dict(product_type=['monthly_averaged_reanalysis'], variable=e['variables'],
                       year=[str(year)], month=[f'{m:02d}' for m in range(1, 13)],
                       time=['00:00'], data_format='netcdf', download_format='unarchived')
        # No area restriction: the request covers the entire ERA5-Land globe.
        job_file = run_path(config, 'data', 'jobs', f'{year}.json')
        if not native.exists():
            # Each worker has its own HTTP session. Credentials never enter manifests.
            from cdsapi.api import get_url_key_verify
            url, key, verify = get_url_key_verify(None, None, None)
            client = Client(url=url, key=key, verify=verify,
                            timeout=120, maximum_tries=5, retry_after=10,
                            sleep_max=30, progress=False,
                            log_callback=lambda *a, **kw: None)
            if job_file.exists():
                job = json.loads(job_file.read_text())
                if job['request'] != request:
                    raise RuntimeError('Saved CDS request differs from this protocol')
                remote = client.get_remote(job['request_id'])
            else:
                remote = client.submit(e['dataset'], request)
                write_json(job_file, dict(request_id=remote.request_id, request=request))
            print(f'dewpoint_request year={year} status={remote.status}', flush=True)
            part = native.with_suffix('.nc.part')
            remote.download(str(part))
            if not part.exists() or part.stat().st_size == 0:
                raise RuntimeError('Empty CDS download')
            part.replace(native)
        native_hash = sha256_file(native)
        reference = project_path('data', 'interim', f'era5_land_{year}_0p5.npz')
        audit = aggregate_dewpoint(native, year, reference, target)
        write_json(receipt, manifest('global-dewpoint-download', config_hash(config),
                                     [target, reference], dataset=e['dataset'], request=request,
                                     native_sha256=native_hash, native_bytes=native.stat().st_size,
                                     native_retained=e.get('retain_native', True),
                                     **audit))
        if not e.get('retain_native', True):
            native.unlink()
        print(f'dewpoint_year_complete year={year} bytes={target.stat().st_size}', flush=True)
        return target

    paths = []
    with ThreadPoolExecutor(max_workers=e['download_workers']) as pool:
        futures = {pool.submit(one_year, year): year for year in range(first, last + 1)}
        for future in as_completed(futures):
            paths.append(future.result())
    output = run_path(config, 'results', 'manifests', 'download-global-dewpoint.json')
    write_json(output, manifest('download-global-dewpoint', config_hash(config), sorted(paths),
                                years=[first, last], coverage='global', area_restriction=None))
    return output


def prepare(config):
    first, last = config['era5']['years']
    target = run_path(config, 'data', 'processed', 'monthly_series.npz')
    preparation = run_path(config, 'results', 'manifests', 'prepare.json')
    if preparation.exists():
        payload = json.loads(preparation.read_text())
        if payload['config_sha256'] != config_hash(config):
            raise RuntimeError('Prepared series uses a different configuration; use a new run directory')
        verify_manifest_inputs(payload)
        return target
    baseline = project_path('data', 'processed', 'climate_features.npz')
    with np.load(baseline) as d:
        old = {key: d[key].copy() for key in d.files}
    # Use exact original coordinate IDs, not a newly constructed 0.5-degree grid.
    with np.load(project_path('data', 'interim', f'era5_land_{first}_0p5.npz')) as d:
        lat, lon = np.meshgrid(d['latitude'], normalize_longitude(d['longitude']), indexing='ij')
    all_ids = np.array([f'{a:.3f}_{b:.3f}' for a, b in zip(lat.ravel(), lon.ravel())])
    lookup = {key: i for i, key in enumerate(all_ids)}
    index = np.array([lookup[key] for key in old['cell_id']])
    series = {name: [] for name in ('temperature_c', 'precipitation_mm', 'dewpoint_c')}
    inputs = [baseline, Path(__file__)]
    for year in range(first, last + 1):
        paths = [project_path('data', 'interim', f'era5_land_{year}_0p5.npz'),
                 run_path(config, 'data', 'interim', f'dewpoint_{year}_0p5.npz')]
        receipt = run_path(config, 'results', 'manifests', f'download-{year}.json')
        verify_manifest_inputs(json.loads(receipt.read_text()))
        for path in paths:
            with np.load(path) as d:
                for key in series:
                    if key in d:
                        series[key].append(d[key].reshape(12, -1)[:, index])
        inputs.extend([*paths, receipt])
    series = {key: np.stack(value) for key, value in series.items()}
    valid = np.logical_and.reduce([np.isfinite(v).all(axis=(0, 1)) for v in series.values()])
    if not valid.any():
        raise RuntimeError('No cells have complete matched moisture records')
    series = {key: value[:, :, valid] for key, value in series.items()}
    rh, vpd = moisture_from_monthly_means(series['temperature_c'], series['dewpoint_c'])
    series.update(relative_humidity_pct_approx=rh.astype(np.float32), vpd_kpa_approx=vpd.astype(np.float32))
    metadata = {key: old[key][valid] for key in ('latitude', 'longitude', 'area_weights', 'cell_id')}
    # Confirm refreshed T/P uses exactly the old climatology convention.
    refreshed = np.concatenate([series['temperature_c'].mean(0).T, series['precipitation_mm'].mean(0).T], axis=1)
    if not np.allclose(refreshed, old['features'][valid], rtol=2e-6, atol=2e-4):
        raise ValueError('Refreshed temperature/precipitation differs from original climatology')
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **series, **metadata, years=np.arange(first, last + 1))
    audit = dict(original_cells=len(valid), retained_cells=int(valid.sum()), excluded_cells=int((~valid).sum()),
                 rh_above_100_count=int((rh > 100).sum()), vpd_below_zero_count=int((vpd < 0).sum()),
                 max_dewpoint_excess_c=float(np.max(series['dewpoint_c'] - series['temperature_c'])),
                 rh_range_pct=[float(rh.min()), float(rh.max())],
                 vpd_range_kpa=[float(vpd.min()), float(vpd.max())],
                 approximation='FAO-56 saturation over liquid water applied to spatially aggregated monthly means; not mean hourly RH/VPD',
                 cold_climate_note='Water-reference saturation convention retained below freezing; no ice-reference correction',
                 baseline_archive_note='Original T/P archive reused; dew point retrieved later from current CDS archive',
                 clipping='none', years=[first, last], coverage='global')
    write_json(run_path(config, 'results', 'metrics', 'data-audit.json'), audit)
    write_json(preparation,
               manifest('prepare-global-humidity', config_hash(config), [*inputs, target], **audit))
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['download', 'prepare', 'fit', 'evaluate', 'all'])
    parser.add_argument('--config', type=Path, default=project_path('configs', 'global-humidity.yaml'))
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command in ('download', 'all'):
        print(download(config), flush=True)
    if args.command in ('prepare', 'all'):
        print(prepare(config), flush=True)
    if args.command in ('fit', 'evaluate', 'all'):
        from .global_humidity_modeling import fit, evaluate
        if args.command in ('fit', 'all'):
            print(fit(config), flush=True)
        if args.command in ('evaluate', 'all'):
            print(evaluate(config), flush=True)


if __name__ == '__main__':
    main()
