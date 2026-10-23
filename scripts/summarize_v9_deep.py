"""Summarize frozen SAITS/BRITS comparisons on the original GP protocol.

No model imports, fitting or inference.  Every result comes from saved native
query predictions and complete-window run tables.  The existing k=0 benchmark
is a different task and is never modified by this script.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GP = ROOT / 'results/cross_unit_design_20261017_r2'
DEEP = ROOT / 'results/v9_deep_baselines_20261019'
OUT = DEEP / 'comparison'
LOCS = [1, 2, 3, 5, 6, 8, 13]
SCHEDULES = ['sync', 'stagger20', 'stagger']
GP_METHODS = ['LIN', 'V4_GP', 'IndependentGP', 'JointNoBorrow', 'SharedInterp', 'JointGP']
DEEP_METHODS = ['SAITS', 'BRITS', 'BRITS_MIT']
METHODS = GP_METHODS + DEEP_METHODS
SEED, NBOOT = 20261018, 20000
KEYS = ['unit', 'rep', 'schedule', 'method']

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()

def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')

def slog(y):
    return np.sign(y) * np.log1p(np.abs(y))

def bootstrap(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    assert len(x), 'No finite locations'
    lo, hi = (np.nan, np.nan)
    if len(x) > 1:
        draws = np.random.default_rng(SEED).choice(x, (NBOOT, len(x)), replace=True)
        lo, hi = np.quantile(np.median(draws, axis=1), [.025, .975])
    return dict(median=float(np.median(x)), ci_low=float(lo), ci_high=float(hi),
                n_locations=len(x), positive_locations=int((x > 0).sum()))

def sufficient(q, scope):
    """Stable sums; R2 uses centered label variation, never classification AUC."""
    q = q[q.is_common] if scope == 'common' else q
    result = q[KEYS + ['location']].copy()
    for scale, y, p in [('raw', q.observed.to_numpy(), q.pred_raw.to_numpy()),
                        ('slog', slog(q.observed.to_numpy()), q.pred_slog.to_numpy())]:
        result['y'] = y
        result['y2'] = y * y
        result['sse'] = (y - p) ** 2
        result['sae'] = np.abs(y - p)
        agg = result.groupby(KEYS + ['location'], sort=False).agg(
            n=('y', 'size'), sum_y=('y', 'sum'), sum_y2=('y2', 'sum'),
            sse=('sse', 'sum'), sae=('sae', 'sum')).reset_index()
        agg['scope'], agg['scale'] = scope, scale
        yield agg

def to_metrics(stats):
    result = stats.copy()
    den = result.sum_y2 - result.sum_y ** 2 / result.n
    result['R2'] = np.where(den > 0, 1 - result.sse / den, np.nan)
    result['RMSE'] = np.sqrt(result.sse / result.n)
    result['MAE'] = result.sae / result.n
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--deep-root', type=Path, default=DEEP)
    args = parser.parse_args()
    deep = args.deep_root
    OUT.mkdir(parents=True, exist_ok=True)
    missing = [str(deep / f'outer_{loc}' / name) for loc in LOCS
               for name in ['runs.parquet', 'query_predictions.parquet']
               if not (deep / f'outer_{loc}' / name).exists()]
    if missing: raise FileNotFoundError('Incomplete real outer-fold outputs; no comparison plotted:\n' + '\n'.join(missing))
    cfg = json.loads((GP / 'protocol.json').read_text(encoding='utf-8'))
    assert cfg['locations'] == LOCS and cfg['k'] == 10 and cfg['repetitions'] == 20
    contexts = pd.read_parquet(GP / 'contexts.parquet')
    source_hash = {}
    for path in [GP / 'data.parquet', GP / 'contexts.parquet', GP / 'protocol.json', GP / 'sampling_costs.csv']:
        source_hash[str(path.relative_to(ROOT))] = sha(path)
    all_runs, all_stats, integrity = [], [], []
    for loc in LOCS:
        qruns, qstats, common_reference = [], [], None
        for origin, folder, methods in [('GP_saved', GP / f'outer_{loc}', GP_METHODS),
                                        ('deep_saved', deep / f'outer_{loc}', DEEP_METHODS)]:
            rpath, qpath = folder / 'runs.parquet', folder / 'query_predictions.parquet'
            for path in [rpath, qpath]: source_hash[str(path.relative_to(ROOT))] = sha(path)
            r, q = pd.read_parquet(rpath), pd.read_parquet(qpath)
            r = r[r.method.isin(methods)].copy(); q = q[q.method.isin(methods)].copy()
            assert set(r.method) == set(methods) and set(q.method) == set(methods)
            assert set(r.schedule) == set(SCHEDULES) and set(q.schedule) == set(SCHEDULES)
            assert r.location.eq(loc).all() and q.location.eq(loc).all()
            assert not r.duplicated(KEYS).any() and not q.duplicated(KEYS + ['row_id']).any()
            assert np.isfinite(q[['observed', 'pred_slog', 'pred_raw']]).all().all()
            assert set(r.rep) == set(range(20))
            support = contexts[contexts.location.eq(loc)][['row_id', 'rep', 'schedule']]
            assert q.merge(support, on=['row_id', 'rep', 'schedule'], how='inner').empty, 'A saved prediction was a selected support'
            for (sch, method), block in q[q.is_common].groupby(['schedule', 'method'], sort=False):
                key = block[['unit', 'rep', 'row_id', 'observed']].sort_values(['unit', 'rep', 'row_id']).reset_index(drop=True)
                if common_reference is None: common_reference = key
                assert key.equals(common_reference), (loc, sch, method, 'Common query changed')
            stats = pd.concat([s for scope in ['common', 'native'] for s in sufficient(q, scope)], ignore_index=True)
            calculated = to_metrics(stats)
            for scale in ['slog', 'raw']:
                for scope in ['common', 'native']:
                    check = calculated[calculated.scale.eq(scale) & calculated.scope.eq(scope)]
                    check = r.merge(check, on=KEYS + ['location'], validate='one_to_one')
                    assert len(check) == len(r)
                    for metric in ['R2', 'RMSE', 'MAE']:
                        a, b = check[f'{metric}_{scale}_{scope}'], check[metric]
                        assert np.allclose(a, b, rtol=1e-7, atol=1e-8, equal_nan=True), (origin, loc, metric, scale, scope, float(np.nanmax(np.abs(a-b))))
            r['source'] = origin
            qruns.append(r); qstats.append(stats)
        both = pd.concat(qruns, ignore_index=True)
        assert both.groupby(['unit', 'rep']).size().eq(len(SCHEDULES) * len(METHODS)).all()
        assert both.groupby(['unit', 'rep']).n_common.nunique().eq(1).all()
        assert both.groupby(['unit', 'rep']).reference_budget.nunique().eq(1).all()
        all_runs.append(both)
        all_stats.append(pd.concat(qstats, ignore_index=True))
        integrity.append(dict(location=loc, methods=len(METHODS), common_query_rows_per_arm=len(common_reference),
                              runs=len(both), saved_metrics_recomputed=True, identical_common_queries=True,
                              query_selected_support_overlap=0))
        print(f'Checked outer {loc}: {len(both)} saved run rows', flush=True)
    runs = pd.concat(all_runs, ignore_index=True)
    stats = pd.concat(all_stats, ignore_index=True)
    metric_columns = [c for c in runs if c.startswith(('R2_', 'RMSE_', 'MAE_', 'budget_'))]
    unit = runs.groupby(['schedule', 'method', 'location', 'unit'])[metric_columns].median().reset_index()
    location = unit.groupby(['schedule', 'method', 'location'])[metric_columns].median().reset_index()
    summary = location.groupby(['schedule', 'method'])[metric_columns].median().reset_index()
    runs.to_parquet(OUT / 'all_runs.parquet', index=False)
    unit.to_csv(OUT / 'unit_metrics.csv', index=False)
    location.to_csv(OUT / 'location_metrics.csv', index=False)
    stats.to_parquet(OUT / 'pooled_sufficient_statistics.parquet', index=False)
    pooled_stats = stats.groupby(['schedule', 'method', 'scope', 'scale'])[['n', 'sum_y', 'sum_y2', 'sse', 'sae']].sum().reset_index()
    pooled = to_metrics(pooled_stats)
    pooled.to_csv(OUT / 'pooled_metrics.csv', index=False)
    boot_rows = []
    for (sch, method), block in location.groupby(['schedule', 'method']):
        for metric in metric_columns:
            boot_rows.append(dict(schedule=sch, method=method, metric=metric, **bootstrap(block[metric])))
    pd.DataFrame(boot_rows).to_csv(OUT / 'location_median_bootstrap.csv', index=False)
    # A risk is a fraction over repeated protocols, not a median of binary events.
    finite = runs[np.isfinite(runs.budget_APE)].copy()
    finite['bad'] = finite.budget_APE > 50
    unit_risk = finite.groupby(['schedule', 'method', 'location', 'unit']).agg(
        risk_fraction=('bad', 'mean'), n_repetitions=('bad', 'size')).reset_index()
    location_risk = unit_risk.groupby(['schedule', 'method', 'location']).risk_fraction.mean().reset_index()
    location_risk['risk_percent'] = 100 * location_risk.risk_fraction
    risk_rows = []
    for (sch, method), block in finite.groupby(['schedule', 'method']):
        loc = location_risk[location_risk.schedule.eq(sch) & location_risk.method.eq(method)]
        risk_rows.append(dict(schedule=sch, method=method, risk_pooled_percent=100*block.bad.mean(),
                              risk_macro_percent=loc.risk_percent.mean(),
                              risk_macro_mean_percent=loc.risk_percent.mean(),
                              risk_location_median_percent=loc.risk_percent.median(),
                              risk_numerator=int(block.bad.sum()), risk_denominator=len(block),
                              **{f'risk_{k}': v for k, v in bootstrap(loc.risk_percent).items()}))
    risk = pd.DataFrame(risk_rows)
    unit_risk.to_csv(OUT / 'risk_by_unit.csv', index=False)
    location_risk.to_csv(OUT / 'risk_by_location.csv', index=False)
    risk.to_csv(OUT / 'risk_summary.csv', index=False)
    summary = summary.merge(risk, on=['schedule', 'method'], validate='one_to_one')
    summary.to_csv(OUT / 'summary.csv', index=False)
    contrast_rows, diff_rows = [], []
    for sch in SCHEDULES:
        pivot = location[location.schedule.eq(sch)].set_index(['location', 'method'])
        for deep_method in DEEP_METHODS:
            for metric in ['R2_slog_common', 'R2_raw_common', 'MAE_slog_common', 'MAE_raw_common', 'budget_APE']:
                a = pivot.xs('JointGP', level='method')[metric].reindex(LOCS)
                b = pivot.xs(deep_method, level='method')[metric].reindex(LOCS)
                delta = (a-b) * (1 if metric.startswith('R2_') else -1)
                for loc, value in delta.items():
                    diff_rows.append(dict(schedule=sch, comparator=deep_method, metric=metric,
                                          location=loc, advantage_JointGP=float(value)))
                contrast_rows.append(dict(schedule=sch, comparator=deep_method, metric=metric,
                                          direction='Positive favors JointGP', **bootstrap(delta)))
    pd.DataFrame(contrast_rows).to_csv(OUT / 'paired_location_contrasts.csv', index=False)
    pd.DataFrame(diff_rows).to_csv(OUT / 'paired_location_differences.csv', index=False)
    # Equal-location ECDF: median repetition APE per unit-year, then total
    # weight 1/7 at each location.  The >50% tail of THIS curve is not the
    # repeated-protocol risk in panel e; both estimands are explicitly saved.
    selected = [('sync', 'LIN'), ('sync', 'V4_GP'), ('stagger', 'JointGP')]
    selected += [('stagger', method) for method in DEEP_METHODS]
    ecdf_rows, ecdf_mapping = [], []
    for sch, method in selected:
        block = unit[unit.schedule.eq(sch) & unit.method.eq(method) & np.isfinite(unit.budget_APE)].copy()
        counts = block.groupby('location').unit.transform('size')
        block['weight'] = 1 / len(LOCS) / counts
        assert np.isclose(block.weight.sum(), 1)
        block = block.sort_values(['budget_APE', 'location', 'unit']).reset_index(drop=True)
        block['ecdf'] = block.weight.cumsum()
        block['source_metric'] = 'Per-unit-year median across 20 repetitions'
        ecdf_rows.append(block[['schedule', 'method', 'location', 'unit', 'budget_APE', 'weight', 'ecdf', 'source_metric']])
        rr = risk[risk.schedule.eq(sch) & risk.method.eq(method)].iloc[0]
        ecdf_mapping.append(dict(schedule=sch, method=method,
            equal_location_median_unit_APE_tail_gt50_percent=100*block.loc[block.budget_APE>50,'weight'].sum(),
            repeated_protocol_risk_macro_mean_percent=rr.risk_macro_mean_percent,
            repeated_protocol_risk_location_median_percent=rr.risk_location_median_percent,
            repeated_protocol_risk_pooled_percent=rr.risk_pooled_percent))
    pd.concat(ecdf_rows, ignore_index=True).to_csv(OUT / 'budget_APE_equal_location_ECDF.csv', index=False)
    pd.DataFrame(ecdf_mapping).to_csv(OUT / 'ECDF_risk_estimand_mapping.csv', index=False)
    protocol = dict(seed=SEED, bootstrap_draws=NBOOT, locations=LOCS, methods=METHODS, schedules=SCHEDULES,
        k=10, repetitions=20, primary_scope='Identical common unmeasured query rows across methods and all three schedules',
        hierarchy='Median repetitions within unit-year; median unit-years within location; median seven locations',
        pooled='All common query-node-repetition rows pooled; reported separately from location medians',
        risk='Repeated-protocol indicator budget_APE>50; mean repetitions/unit, mean units/location; median locations is main display; pooled and mean locations also saved',
        ECDF='Median-repetition APE per unit-year; each location total weight 1/7; no claim that its tail equals repeated-protocol risk',
        contrasts='Same-schedule JointGP minus deep comparator for R2; comparator minus JointGP for error metrics',
        missing_policy='Nonfinite metric excluded only for its summary; all run rows retained; finite location counts saved',
        output='Inverse-signed-log point for all methods; no new correction or GP inference',
        benchmark_boundary='This local-observation imputation task is not the 20-model zero-shot task')
    dump(OUT / 'comparison_protocol.json', protocol)
    dump(OUT / 'source_sha256.json', source_hash)
    dump(OUT / 'environment.json', dict(python=sys.version, platform=platform.platform(), numpy=np.__version__, pandas=pd.__version__))
    dump(OUT / 'integrity_audit.json', dict(passed=True, folds=integrity, runs=len(runs),
        unit_years=runs.unit.nunique(), methods=METHODS, code_sha256=sha(__file__),
        source_files_unchanged=all(sha(ROOT/path)==value for path,value in source_hash.items()),
        model_fitting=False, GP_inference=False))
    print(summary[['schedule','method','R2_slog_common','R2_raw_common','budget_APE','risk_location_median_percent','risk_pooled_percent']].round(5).to_string(index=False))

if __name__ == '__main__': main()
