"""Observed cross-unit synchrony and saved GP corrections; no fitting/inference.

The observational part deliberately uses no fitted prior or residual.  Its signal
is the cross-unit mean of independently centred observed unit-year series.
Irregular observations are compared by actual calendar lag, not array index.
Saved rep-0 posterior decompositions are joined to the centrally declared v8
event/rainfall strata.  The latter remains an association diagnostic.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/cross_unit_design_20261017_r2'
SOURCE = BASE / 'data.parquet'
DECOMP = (ROOT / 'results/v6_figure_extensions_20261018/'
          'information_borrowing/query_decomposition_rep0.parquet')
SHAP_IMPORTANCE = ROOT / 'results/v7_hgb_shap_20261018/global_importance.csv'
OUT = ROOT / 'results/v8_mechanism_20261018/observational'
ANNOTATIONS = ROOT / 'results/v8_mechanism_20261018/node_annotations.parquet'
SEED = 20261018
N_BOOT = 20000
LOCATIONS = [1, 2, 3, 5, 6, 8, 13]
LAG_BINS = [(1, 3), (4, 7), (8, 14), (15, 21), (22, 35), (36, 56),
            (57, 84), (85, 126), (127, 182), (183, 366)]
MIN_ACF_PAIRS = 5


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def json_clean(x):
    if isinstance(x, dict):
        return {str(k): json_clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def write_json(path: Path, obj):
    path.write_text(json.dumps(json_clean(obj), ensure_ascii=False, indent=2),
                    encoding='utf-8')


def safe_pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return np.nan, 'fewer_than_three_paired_dates'
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, 'constant_series'
    return float(np.corrcoef(x, y)[0, 1]), 'ok'


def location_ci(values, rng):
    """Percentile bootstrap of the location-median estimand, never row bootstrap."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return dict(estimate=np.nan, ci_lower=np.nan, ci_upper=np.nan,
                    n_locations=0, bootstrap_replicates=N_BOOT)
    if len(v) == 1:
        return dict(estimate=float(v[0]), ci_lower=np.nan, ci_upper=np.nan,
                    n_locations=1, bootstrap_replicates=N_BOOT)
    b = np.median(v[rng.integers(0, len(v), size=(N_BOOT, len(v)))], axis=1)
    return dict(estimate=float(np.median(v)), ci_lower=float(np.quantile(b, .025)),
                ci_upper=float(np.quantile(b, .975)), n_locations=len(v),
                bootstrap_replicates=N_BOOT)


def correlation_outputs(data, rng):
    d = data.copy()
    d['raw'] = d['N2O gN/ha/d']
    d['slog'] = np.sign(d['raw']) * np.log1p(np.abs(d['raw']))
    node_parts, pair_rows, group_rows, loo_rows = [], [], [], []
    for scale in ['raw', 'slog']:
        d['unit_year_mean'] = d.groupby('unit')[scale].transform('mean')
        d['centered_flux'] = d[scale] - d['unit_year_mean']
        z = d[['row_id', 'group', 'unit', 'Date', 'location_group',
               'unit_year_mean', 'centered_flux']].copy()
        z['scale'] = scale
        same_date = z.groupby(['group', 'Date'])['centered_flux']
        z['other_unit_mean'] = (same_date.transform('sum') - z['centered_flux']) / (
            same_date.transform('size') - 1)
        node_parts.append(z)
        for (loc, group), g in z.groupby(['location_group', 'group'], sort=True):
            p = g.pivot(index='Date', columns='unit', values='centered_flux').sort_index()
            this_pairs = []
            for u1, u2 in itertools.combinations(p.columns, 2):
                q = p[[u1, u2]].dropna()
                r, reason = safe_pearson(q[u1], q[u2])
                row = dict(location=int(loc), group=group, scale=scale,
                           unit_a=u1, unit_b=u2, n_paired_dates=len(q),
                           r=r, status=reason)
                this_pairs.append(row)
                pair_rows.append(row)
            pair_frame = pd.DataFrame(this_pairs)
            finite = pair_frame['r'].dropna()
            loo_r, reason = safe_pearson(g['centered_flux'], g['other_unit_mean'])
            group_rows.append(dict(location=int(loc), group=group, scale=scale,
                                   n_units=p.shape[1], n_dates=p.shape[0],
                                   n_nodes=len(g), n_unit_pairs=len(pair_frame),
                                   n_valid_pairs=len(finite),
                                   median_pair_r=finite.median(),
                                   loo_other_mean_r=loo_r, loo_status=reason))
        for loc, g in z.groupby('location_group'):
            r, reason = safe_pearson(g['centered_flux'], g['other_unit_mean'])
            loo_rows.append(dict(location=int(loc), scale=scale,
                                 n_nodes=len(g), r=r, status=reason))
    nodes = pd.concat(node_parts, ignore_index=True)
    pair = pd.DataFrame(pair_rows)
    groups = pd.DataFrame(group_rows)
    pooled_loo = pd.DataFrame(loo_rows)
    loc = groups.groupby(['scale', 'location'], as_index=False).agg(
        median_pair_r=('median_pair_r', 'median'),
        median_siteyear_loo_r=('loo_other_mean_r', 'median'),
        n_siteyears=('group', 'nunique'), n_nodes=('n_nodes', 'sum'),
        n_unit_pairs=('n_unit_pairs', 'sum'), n_valid_pairs=('n_valid_pairs', 'sum'))
    loc = loc.merge(pooled_loo.rename(columns={'r': 'pooled_centered_loo_r',
                                               'n_nodes': 'pooled_n_nodes',
                                               'status': 'pooled_loo_status'}),
                    on=['scale', 'location'], validate='one_to_one')
    summaries = []
    for scale, g in loc.groupby('scale'):
        for metric in ['median_pair_r', 'median_siteyear_loo_r', 'pooled_centered_loo_r']:
            summaries.append(dict(scale=scale, metric=metric,
                                  **location_ci(g[metric], rng)))
    nodes.to_parquet(OUT / 'centered_observations.parquet', index=False)
    pair.to_csv(OUT / 'correlation_unit_pairs.csv', index=False)
    groups.to_csv(OUT / 'correlation_by_siteyear.csv', index=False)
    loc.to_csv(OUT / 'correlation_by_location.csv', index=False)
    pd.DataFrame(summaries).to_csv(OUT / 'correlation_summary.csv', index=False)
    return nodes, pair, groups, loc, summaries


def efold_crossing(g):
    """First supported bin crossing with a declared lag-zero anchor; no fit.

    Interpolation is a descriptive bin-curve estimate. The actual bins bounding
    the crossing are exported, and missing initial/adjacent bins make the
    crossing unresolved rather than bridged over an arbitrary gap.
    """
    threshold = np.exp(-1)
    z = g.sort_values('lag_bin_index')
    previous_x, previous_y, previous_index, previous_low, previous_high = 0., 1., -1, 0., 0.
    seen_supported, records = 0, []
    for row in z.itertuples():
        valid = np.isfinite(row.acf) and row.n_pairs >= MIN_ACF_PAIRS
        if not valid:
            continue
        seen_supported += 1
        if row.acf <= threshold and previous_y > threshold:
            if row.lag_bin_index != previous_index + 1:
                return dict(efold_days=np.nan, status='crossing_bracket_has_missing_bins',
                            bracket_left_days=previous_x, bracket_right_days=row.mean_lag_days,
                            bracket_left_acf=previous_y, bracket_right_acf=row.acf,
                            crossing_lag_lower=previous_low,
                            crossing_lag_upper=row.lag_upper,
                            n_supported_bins=seen_supported)
            x = previous_x + (threshold - previous_y) * (
                row.mean_lag_days - previous_x) / (row.acf - previous_y)
            return dict(efold_days=float(x), status='crossing_estimated',
                        bracket_left_days=previous_x, bracket_right_days=row.mean_lag_days,
                        bracket_left_acf=previous_y, bracket_right_acf=row.acf,
                        crossing_lag_lower=previous_low,
                        crossing_lag_upper=row.lag_upper,
                        n_supported_bins=seen_supported)
        previous_x, previous_y = row.mean_lag_days, row.acf
        previous_index = row.lag_bin_index
        previous_low, previous_high = row.lag_lower, row.lag_upper
        records.append(row)
    return dict(efold_days=np.nan,
                status='no_supported_crossing' if seen_supported else 'insufficient_support',
                bracket_left_days=previous_x, bracket_right_days=np.nan,
                bracket_left_acf=previous_y, bracket_right_acf=np.nan,
                crossing_lag_lower=previous_low, crossing_lag_upper=np.nan,
                n_supported_bins=seen_supported)


def autocorrelation_outputs(nodes, rng):
    signal = nodes.groupby(['scale', 'location_group', 'group', 'Date'],
                           as_index=False).agg(shared_observed_signal=('centered_flux', 'mean'),
                                               n_units=('unit', 'nunique'))
    signal = signal.rename(columns={'location_group': 'location'})
    pairs, group_bins, statuses = [], [], []
    for (scale, loc, group), g in signal.groupby(['scale', 'location', 'group'], sort=True):
        g = g.sort_values('Date')
        s = g['shared_observed_signal'].to_numpy(float)
        dates = g['Date'].to_numpy(dtype='datetime64[D]').astype('int64')
        variance = np.mean(s ** 2)
        if variance <= 0 or not np.isfinite(variance):
            statuses.append(dict(scale=scale, location=loc, group=group,
                                 n_dates=len(g), signal_variance=variance,
                                 status='constant_shared_signal'))
            continue
        i, j = np.triu_indices(len(g), 1)
        lag = dates[j] - dates[i]
        product = s[i] * s[j] / variance
        p = pd.DataFrame(dict(scale=scale, location=loc, group=group,
                              date_a=g['Date'].to_numpy()[i], date_b=g['Date'].to_numpy()[j],
                              lag_days=lag, standardized_product=product,
                              n_units=g['n_units'].iloc[0], signal_variance=variance))
        p['lag_bin_index'] = -1
        for k, (low, high) in enumerate(LAG_BINS):
            p.loc[(p.lag_days >= low) & (p.lag_days <= high), 'lag_bin_index'] = k
            q = p[p.lag_bin_index == k]
            group_bins.append(dict(scale=scale, location=loc, group=group,
                                   lag_bin_index=k, lag_lower=low, lag_upper=high,
                                   mean_lag_days=q.lag_days.mean(),
                                   n_pairs=len(q), n_start_dates=q.date_a.nunique(),
                                   acf=q.standardized_product.mean()
                                   if len(q) >= MIN_ACF_PAIRS else np.nan,
                                   unfiltered_acf=q.standardized_product.mean(),
                                   supported=len(q) >= MIN_ACF_PAIRS))
        pairs.append(p)
        statuses.append(dict(scale=scale, location=loc, group=group,
                             n_dates=len(g), signal_variance=variance, status='ok'))
    by_group = pd.DataFrame(group_bins)
    loc_bins = []
    for (scale, loc, k), g in by_group.groupby(['scale', 'location', 'lag_bin_index'], sort=True):
        supported = g[np.isfinite(g.acf)]
        low, high = LAG_BINS[k]
        loc_bins.append(dict(scale=scale, location=loc, lag_bin_index=k,
                             lag_lower=low, lag_upper=high,
                             mean_lag_days=supported.mean_lag_days.mean(),
                             acf=supported.acf.mean(),
                             n_pairs=int(supported.n_pairs.sum()),
                             n_siteyears=len(supported),
                             total_siteyears=len(g),
                             n_start_dates=int(supported.n_start_dates.sum())))
    loc = pd.DataFrame(loc_bins)
    summary_bins = []
    for (scale, k), g in loc.groupby(['scale', 'lag_bin_index'], sort=True):
        lo, hi = LAG_BINS[k]
        c = location_ci(g.acf, rng)
        summary_bins.append(dict(scale=scale, lag_bin_index=k,
                                 lag_lower=lo, lag_upper=hi,
                                 mean_lag_days=g.mean_lag_days.mean(),
                                 acf=c.pop('estimate'), **c,
                                 n_pairs=int(g.n_pairs.sum()),
                                 n_siteyears=int(g.n_siteyears.sum())))
    summary = pd.DataFrame(summary_bins)
    crossings = []
    for (scale, loc_id, group), g in by_group.groupby(['scale', 'location', 'group']):
        crossings.append(dict(level='siteyear', scale=scale, location=loc_id,
                              group=group, **efold_crossing(g)))
    for (scale, loc_id), g in loc.groupby(['scale', 'location']):
        crossings.append(dict(level='location', scale=scale, location=loc_id,
                              group='', **efold_crossing(g)))
    # Median across seven locations at each bin; this curve differs from the
    # median of the seven individual crossing times, both explicitly reported.
    global_crossings = []
    for scale, g in summary.groupby('scale'):
        global_crossings.append(dict(scale=scale, estimand='crossing_of_location_median_curve',
                                     **efold_crossing(g)))
    cross = pd.DataFrame(crossings)
    cross_summary = []
    for scale, g in cross[cross.level == 'location'].groupby('scale'):
        values = g.loc[g.status == 'crossing_estimated', 'efold_days']
        ci = location_ci(values, rng)
        cross_summary.append(dict(scale=scale,
                                  estimand='location_median_of_resolved_crossing_times',
                                  **ci, total_locations=len(g),
                                  n_unresolved_locations=int(g.efold_days.isna().sum())))
    all_pairs = pd.concat(pairs, ignore_index=True)
    signal.to_parquet(OUT / 'shared_observed_signal.parquet', index=False)
    all_pairs.to_parquet(OUT / 'autocorrelation_calendar_pairs.parquet', index=False)
    by_group.to_csv(OUT / 'autocorrelation_by_siteyear.csv', index=False)
    loc.to_csv(OUT / 'autocorrelation_by_location.csv', index=False)
    summary.to_csv(OUT / 'autocorrelation_summary.csv', index=False)
    pd.DataFrame(statuses).to_csv(OUT / 'autocorrelation_siteyear_support.csv', index=False)
    cross.to_csv(OUT / 'autocorrelation_efold.csv', index=False)
    pd.DataFrame(global_crossings).to_csv(OUT / 'autocorrelation_global_crossing.csv', index=False)
    pd.DataFrame(cross_summary).to_csv(OUT / 'autocorrelation_efold_summary.csv', index=False)
    multiplier = brentq(lambda q: (1 + np.sqrt(3) * q) * np.exp(-np.sqrt(3) * q)
                        - np.exp(-1), .01, 10)
    learned = []
    for f in sorted(BASE.glob('outer_*/JointGP_parameters.json')):
        p = json.loads(f.read_text(encoding='utf-8'))
        learned.append(dict(location=int(f.parent.name.split('_')[1]),
                            ell_shared_days=p['ell_shared'], ell_private_days=p['ell_private'],
                            matern32_efold_multiplier=multiplier,
                            shared_efold_days=multiplier * p['ell_shared'],
                            private_efold_days=multiplier * p['ell_private']))
    learned = pd.DataFrame(learned)
    comparison = cross[cross.level == 'location'].merge(learned, on='location',
                                                        validate='many_to_one')
    comparison['empirical_minus_shared_kernel_efold_days'] = (
        comparison.efold_days - comparison.shared_efold_days)
    learned.to_csv(OUT / 'learned_lengthscales_efold.csv', index=False)
    comparison.to_csv(OUT / 'empirical_vs_learned_timescale.csv', index=False)
    return signal, by_group, loc, summary, cross, learned, global_crossings, cross_summary


def identify_strata(annotations):
    """Use the parent protocol's exact node labels; do not rank after seeing errors."""
    aliases = {
        'days_since_N': ['fertilizer_bin', 'days_since_N_bin', 'N_window', 'N_bin',
                         'fertilization_window', 'fertilizer_window'],
        'P3': ['P3_bin', 'P3_quartile', 'P3_stratum'],
        'P7': ['P7_bin', 'P7_quartile', 'P7_stratum'],
    }
    result = {}
    for variable, choices in aliases.items():
        hits = [c for c in choices if c in annotations.columns]
        if not hits:
            raise ValueError(f'No centrally defined stratum column for {variable}; '
                             f'available columns: {list(annotations)}')
        result[variable] = hits[0]
    return result


def correction_outputs(annotations, rng):
    assert annotations.row_id.is_unique, 'Node annotations must be unique by row_id.'
    d = pd.read_parquet(DECOMP)
    assert set(d.schedule.unique()) == {'sync', 'stagger20', 'stagger'}
    assert len(d) == 43464 and d.rep.eq(0).all()
    assert d.groupby('schedule').row_id.nunique().eq(14488).all()
    recompose = d.prior_mean_slog + d.shared_correction_slog + d.private_correction_slog
    assert np.max(np.abs(recompose - d.saved_joint_slog)) < 1e-8
    strata = identify_strata(annotations)
    cols = ['row_id', *strata.values()]
    # Available explanatory metadata are retained without duplicate join names.
    for c in ['days_since_N', 'has_known_N_history', 'P3', 'P7', 'Date',
              'N2O gN/ha/d', 'is_common_query', 'hot_moment']:
        if c in annotations and c not in cols:
            cols.append(c)
    d = d.merge(annotations[cols], on='row_id', how='left', validate='many_to_one',
                indicator='_annotation_merge')
    assert d._annotation_merge.eq('both').all()
    d = d.drop(columns='_annotation_merge')
    long_parts, location_rows, summary_rows = [], [], []
    for variable, stratum_col in strata.items():
        part = d.copy()
        part['variable'] = variable
        part['stratum'] = part[stratum_col].astype('string').fillna('Missing')
        long_parts.append(part)
        for (schedule, stratum, location), g in part.groupby(['schedule', 'stratum', 'location'],
                                                          dropna=False, sort=True):
            location_rows.append(dict(variable=variable, schedule=schedule, stratum=stratum,
                                      location=int(location), n_query_nodes=len(g),
                                      n_siteyears=g.group.nunique(), n_unit_years=g.unit.nunique(),
                                      median_abs_shared_correction_slog=g.abs_shared_correction_slog.median(),
                                      mean_abs_shared_correction_slog=g.abs_shared_correction_slog.mean(),
                                      median_shared_correction_slog=g.shared_correction_slog.median(),
                                      fraction_positive_shared=g.shared_correction_slog.gt(0).mean(),
                                      median_abs_private_correction_slog=g.abs_private_correction_slog.median(),
                                      median_cross_unit_weight_fraction=g.cross_unit_abs_weight_fraction.median()))
    loc = pd.DataFrame(location_rows)
    for (variable, schedule, stratum), g in loc.groupby(['variable', 'schedule', 'stratum'], sort=True):
        q = d[d[strata[variable]].astype('string').fillna('Missing').eq(stratum)
              & d.schedule.eq(schedule)]
        for metric in ['median_abs_shared_correction_slog', 'median_shared_correction_slog',
                       'median_abs_private_correction_slog', 'median_cross_unit_weight_fraction']:
            pooled_column = {'median_abs_shared_correction_slog': 'abs_shared_correction_slog',
                             'median_shared_correction_slog': 'shared_correction_slog',
                             'median_abs_private_correction_slog': 'abs_private_correction_slog',
                             'median_cross_unit_weight_fraction': 'cross_unit_abs_weight_fraction'}[metric]
            summary_rows.append(dict(variable=variable, schedule=schedule, stratum=stratum,
                                      metric=metric, **location_ci(g[metric], rng),
                                      pooled_node_median=q[pooled_column].median(),
                                      n_query_nodes=int(g.n_query_nodes.sum()),
                                      location_ids=';'.join(str(x) for x in sorted(g.location.unique()))))
    # Within-location contrasts retained only for locations represented in both
    # strata.  No pseudo-location fills and no assumption of seven for every bin.
    contrasts = []
    for (variable, schedule), g in loc.groupby(['variable', 'schedule'], sort=True):
        pivot = g.pivot(index='location', columns='stratum',
                        values='median_abs_shared_correction_slog')
        for low, high in itertools.combinations(pivot.columns, 2):
            paired = pivot[[low, high]].dropna()
            if not len(paired):
                continue
            delta = paired[high] - paired[low]
            contrasts.append(dict(variable=variable, schedule=schedule,
                                  stratum_a=low, stratum_b=high,
                                  difference='median_abs_shared_b_minus_a',
                                  **location_ci(delta, rng),
                                  location_ids=';'.join(str(x) for x in paired.index)))
    d.to_parquet(OUT / 'shared_correction_nodes_rep0.parquet', index=False)
    loc.to_csv(OUT / 'shared_correction_by_location.csv', index=False)
    pd.DataFrame(summary_rows).to_csv(OUT / 'shared_correction_summary.csv', index=False)
    pd.DataFrame(contrasts).to_csv(OUT / 'shared_correction_paired_contrasts.csv', index=False)
    return loc, summary_rows, contrasts, strata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--annotations', type=Path, default=ANNOTATIONS)
    parser.add_argument('--skip-corrections', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sources = [SOURCE, DECOMP, SHAP_IMPORTANCE,
               *sorted(BASE.glob('outer_*/JointGP_parameters.json'))]
    if not args.skip_corrections:
        sources.append(args.annotations)
    protocol_source = ROOT / 'results/v8_mechanism_20261018/analysis_protocol.json'
    if protocol_source.exists():
        sources.append(protocol_source)
        central_protocol = json.loads(protocol_source.read_text(encoding='utf-8'))
        assert central_protocol['seed'] == SEED
        assert central_protocol['bootstrap_draws'] == N_BOOT
    before = {str(p.relative_to(ROOT)): sha256(p) for p in sources}
    data = pd.read_parquet(SOURCE)
    assert len(data) == 23724 and data.row_id.is_unique
    assert data.unit.nunique() == 444 and data.group.nunique() == 30
    assert sorted(data.location_group.unique().tolist()) == LOCATIONS
    assert data['N2O gN/ha/d'].notna().all()
    rng = np.random.default_rng(SEED)
    node, pair, group, loc, corr_summary = correlation_outputs(data, rng)
    acf = autocorrelation_outputs(node, rng)
    corrections, correction_strata = None, None
    if not args.skip_corrections:
        annotations = pd.read_parquet(args.annotations)
        corrections = correction_outputs(annotations, rng)
        correction_strata = corrections[3]
    # A side-by-side evidence index, not a numerical equivalence between SHAP
    # importance and GP correction magnitude.  The existing SHAP scope is 14
    # held-out locations, whereas these correction strata have at most seven.
    shap = pd.read_csv(SHAP_IMPORTANCE, index_col=0).reset_index(names='feature')
    shap['global_rank'] = np.arange(1, len(shap) + 1)
    shap = shap[shap.feature.isin(['days_since_N', 'P3', 'P7', 'N90', 'MAP mm'])].copy()
    shap['source_scope'] = 'HGB prior; 14 held-out locations; equal-location mean absolute SHAP'
    shap['comparison_boundary'] = ('Feature relevance only; no SHAP direction, causal effect, '
                                    'or attribution of conditioned JointGP supplied by this table')
    shap.to_csv(OUT / 'saved_HGB_SHAP_context.csv', index=False)
    after = {str(p.relative_to(ROOT)): sha256(p) for p in sources}
    assert before == after, 'A read-only source changed during analysis.'
    # There is no model object load, fitting or GP-conditioning call in this script.
    checks = dict(source_hashes_unchanged=True, training_calls=0,
                  gp_inference_calls=0, n_observed_nodes=len(data),
                  n_centered_scale_nodes=len(node), n_unit_years=data.unit.nunique(),
                  n_siteyears=data.group.nunique(), locations=LOCATIONS,
                  preserved_negative_flux_nodes=int(data['N2O gN/ha/d'].lt(0).sum()),
                  pair_correlations_in_unit_interval=bool(pair.r.dropna().between(-1-1e-12, 1+1e-12).all()),
                  unit_year_centering_max_abs_mean=float(node.groupby(['scale', 'unit']).centered_flux.mean().abs().max()),
                  correction_stage='skipped' if args.skip_corrections else 'complete')
    assert checks['pair_correlations_in_unit_interval']
    assert checks['unit_year_centering_max_abs_mean'] < 1e-9
    write_json(OUT / 'checks.json', checks)
    protocol = dict(
        analysis='v8 observed cross-unit synchrony and saved shared GP corrections',
        timestamp_utc=datetime.now(timezone.utc).isoformat(), seed=SEED,
        scales={'raw': 'Observed N2O g N ha-1 d-1',
                'slog': 'sign(y)*log1p(abs(y)); centering after transform'},
        correlation='Each unit-year is centered using its own observed window mean. '
                    'For every distinct unit pair within site-year, Pearson r is computed '
                    'on paired actual dates; constant/insufficient series retained with status. '
                    'Location summary is median over site-year median pair r. Pearson r for '
                    'an individual pair is invariant to centering; centering matters for pooled '
                    'cross-unit signals. Separate leave-one-unit-out same-day mean correlations '
                    'are provided, including location pooled centered correlations.',
        shared_signal='At every observed site-year date, arithmetic mean of unit-year-centered '
                      'flux on the stated scale; no fitted-model residuals used.',
        autocorrelation='All distinct date pairs within site-year, actual integer calendar lag. '
                        'Product s(t)*s(t+lag)/mean_t(s(t)^2); no lag-specific recentering, '
                        'no date interpolation. Equal site-year mean within location, then '
                        'location median. Nonstationary empirical correlations may exceed one. '
                        'All observed window dates are used, not only common query nodes.',
        lag_bins_days=LAG_BINS, min_siteyear_pairs_per_supported_bin=MIN_ACF_PAIRS,
        efold='First supported consecutive-bin crossing of exp(-1), linearly interpolated '
              'between mean actual lags; lag-zero anchor is one. Missing crossing bins give '
              'unresolved status. The crossing bracket is reported; a binned crossing is '
              'descriptive and is not a fitted process parameter. No crossing is never filled.',
        learned_comparison='Matérn32 correlation is (1+sqrt(3)*d/ell)*exp(-sqrt(3)*d/ell). '
                           'Its e-fold distance is solved numerically and compared on the same '
                           'distance definition. Parameters are learned in seven leave-location '
                           'training folds; observed held-out-location covariance is a descriptive '
                           'comparison, not an independent external validation dataset.',
        correction='Existing JointGP decomposition at fixed rep0; absolute shared signed-log '
                   'correction median within each location/event bin, followed by location '
                   'median. Also signed median, private magnitude and cross-unit weights. '
                   'Annotations/thresholds are reused from the central v8 protocol without '
                   'consulting model error. Missing-event/rain strata retained explicitly.',
        correction_stratum_columns=correction_strata,
        uncertainty='20000 location bootstrap draws, resampling available locations as entire '
                    'units and recomputing their median; percentile 95% intervals. Bin-wise '
                    'effective location count and IDs retained; fewer than seven are never '
                    'represented as seven. Contrast intervals use within-location differences.',
        interpretation='Process-consistent association only. No causal effect, biochemical '
                       'pathway attribution or independent daily ground truth. SHAP explains '
                       'the HGB prior rather than the conditioned JointGP.',
        source_hashes=before)
    write_json(OUT / 'analysis_protocol.json', protocol)
    write_json(OUT / 'environment.json', dict(python=sys.version, platform=platform.platform(),
                                               numpy=np.__version__, pandas=pd.__version__,
                                               scipy=scipy.__version__, script_sha256=sha256(Path(__file__))))
    write_json(OUT / 'result_summary.json', dict(
        correlations=corr_summary, global_acf_crossings=acf[6],
        location_acf_crossings=acf[7],
        learned_shared_ell_range=acf[5].ell_shared_days.agg(['min', 'max']).to_dict(),
        learned_shared_efold_range=acf[5].shared_efold_days.agg(['min', 'max']).to_dict(),
        matern32_efold_multiplier=acf[5].matern32_efold_multiplier.iloc[0],
        correction_summary=None if corrections is None else corrections[1], checks=checks))
    artifacts = []
    for p in sorted(OUT.iterdir()):
        if p.is_file() and p.name != 'artifact_hashes.csv':
            artifacts.append(dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size,
                                  sha256=sha256(p)))
    pd.DataFrame(artifacts).to_csv(OUT / 'artifact_hashes.csv', index=False)
    print(json.dumps(json_clean(dict(checks=checks, correlations=corr_summary,
                                     global_acf_crossings=acf[6],
                                     location_acf_crossings=acf[7],
                                     correction_stage=checks['correction_stage'])),
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
