"""2026-10-21 revision analyses from saved results only (no fitting, no inference).

1. Matched paired contrasts of JointGP against same-schedule comparators, with the
   v9 location bootstrap (seed 20261018, 20,000 draws) and exact two-sided sign tests.
2. Leave-one-location-out medians of the key contrasts.
3. Window-budget signed error by location, output rule and unit-year hot-node share.

Inputs: v9 comparison tables, v6 output-scope unit runs, v8 hot-window unit summary.
"""
from __future__ import annotations
import hashlib, json
from math import comb
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V9 = ROOT / 'results/v9_deep_baselines_20261019/comparison'
V6 = ROOT / 'results/v6_output_scope_20261017'
V8 = ROOT / 'results/v8_mechanism_20261018/event_performance'
OUT = ROOT / 'results/revision_20261021'
OUT.mkdir(parents=True, exist_ok=True)
SEED, NBOOT = 20261018, 20000
LOCS = [1, 2, 3, 5, 6, 8, 13]
SCHEDULES = ['sync', 'stagger20', 'stagger']
COMPARATORS = ['IndependentGP', 'JointNoBorrow', 'V4_GP', 'SharedInterp', 'LIN']
# +1: larger is better for JointGP; -1: smaller is better.
METRICS = {'R2_slog_common': 1, 'R2_raw_common': 1, 'MAE_slog_common': -1,
           'MAE_raw_common': -1, 'budget_APE': -1, 'risk_percent': -1}
SOURCES = [V9/'location_metrics.csv', V9/'risk_by_location.csv', V9/'summary.csv',
           V6/'all_runs.parquet', V6/'location_metrics.csv', V8/'hot_window_unit_summary.csv']

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def bootstrap(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    draws = np.random.default_rng(SEED).choice(x, (NBOOT, len(x)), replace=True)
    lo, hi = np.quantile(np.median(draws, axis=1), [.025, .975])
    return float(np.median(x)), float(lo), float(hi)

def sign_test(k, n):
    """Exact two-sided binomial sign test, p = 0.5, ties excluded upstream."""
    tail = sum(comb(n, i) for i in range(min(k, n-k)+1)) / 2**n
    return min(1.0, 2*tail)

def location_table():
    loc = pd.read_csv(V9/'location_metrics.csv')
    risk = pd.read_csv(V9/'risk_by_location.csv')[['schedule', 'method', 'location', 'risk_percent']]
    loc = loc.merge(risk, on=['schedule', 'method', 'location'], how='left', validate='one_to_one')
    assert sorted(loc.location.unique()) == LOCS
    return loc

def advantage(loc, schedule, comparator, metric):
    s = loc[loc.schedule.eq(schedule)].set_index(['method', 'location'])[metric]
    d = METRICS[metric] * (s.loc['JointGP'] - s.loc[comparator])
    return d.sort_index()

def interaction(loc, metric):
    """(Joint - Independent) under full staggering minus the same under sync."""
    return (advantage(loc, 'stagger', 'IndependentGP', metric)
            - advantage(loc, 'sync', 'IndependentGP', metric)).sort_index()

def matched_contrasts(loc):
    rows, diffs = [], []
    jobs = [(s, c) for s in SCHEDULES for c in COMPARATORS]
    for metric in METRICS:
        for schedule, comparator in jobs:
            d = advantage(loc, schedule, comparator, metric)
            rows.append(summarise(d, schedule, f'JointGP vs {comparator}', metric))
            diffs += [dict(schedule=schedule, contrast=f'JointGP vs {comparator}', metric=metric,
                           location=int(l), advantage_JointGP=float(v)) for l, v in d.items()]
        d = interaction(loc, metric)
        rows.append(summarise(d, 'stagger-sync', 'Interaction (Joint-Independent)', metric))
        diffs += [dict(schedule='stagger-sync', contrast='Interaction (Joint-Independent)', metric=metric,
                       location=int(l), advantage_JointGP=float(v)) for l, v in d.items()]
    return pd.DataFrame(rows), pd.DataFrame(diffs)

def summarise(d, schedule, contrast, metric):
    med, lo, hi = bootstrap(d.values)
    k, ties = int((d > 0).sum()), int((d == 0).sum())
    n = len(d) - ties
    return dict(schedule=schedule, contrast=contrast, metric=metric,
                direction='Positive favours JointGP', median=med, ci_low=lo, ci_high=hi,
                n_locations=len(d), favours_JointGP=k, ties=ties, sign_test_p=sign_test(k, n))

def leave_one_out(diffs):
    keys = [('stagger', 'JointGP vs IndependentGP'), ('stagger', 'JointGP vs JointNoBorrow'),
            ('stagger', 'JointGP vs V4_GP'), ('stagger', 'JointGP vs SharedInterp'),
            ('stagger-sync', 'Interaction (Joint-Independent)')]
    rows = []
    for metric in ['R2_slog_common', 'R2_raw_common', 'budget_APE']:
        for schedule, contrast in keys:
            d = diffs[diffs.schedule.eq(schedule) & diffs.contrast.eq(contrast) & diffs.metric.eq(metric)]
            d = d.set_index('location').advantage_JointGP.sort_index()
            full = float(np.median(d))
            for drop in LOCS:
                rest = d.drop(drop)
                rows.append(dict(schedule=schedule, contrast=contrast, metric=metric, dropped_location=drop,
                                 median_without=float(np.median(rest)), full_median=full,
                                 favours_JointGP=int((rest > 0).sum()), n_locations=len(rest)))
    return pd.DataFrame(rows)

def budget_tables():
    runs = pd.read_parquet(V6/'all_runs.parquet')
    v6loc = pd.read_csv(V6/'location_metrics.csv')
    v6loc = v6loc[v6loc.scope.eq('all')]
    bylocation = v6loc[['schedule', 'method', 'output', 'location', 'budget_signed_percent',
                        'budget_bias', 'budget_APE', 'n_units']].copy()
    # Location reference mass ratio: summed reconstruction / summed reference over unit-reps.
    mass = (runs.groupby(['schedule', 'method', 'output', 'location'])
                .agg(pred=('pred_budget', 'sum'), ref=('reference_budget', 'sum')).reset_index())
    mass['mass_ratio_percent'] = 100 * (mass.pred / mass.ref - 1)
    bylocation = bylocation.merge(mass[['schedule', 'method', 'output', 'location', 'mass_ratio_percent']],
                                  on=['schedule', 'method', 'output', 'location'], validate='one_to_one')
    # Unit-year medians across 20 allocations, linked to reference hot-node share.
    unit = (runs.groupby(['schedule', 'method', 'output', 'location', 'unit'])
                .agg(signed_percent=('budget_signed_percent', 'median'),
                     reference_budget=('reference_budget', 'first'),
                     n_reps=('rep', 'nunique')).reset_index())
    assert unit.n_reps.eq(20).all()
    hot = pd.read_csv(V8/'hot_window_unit_summary.csv')
    hot = hot[hot.arm.eq('stagger_Joint')][['unit', 'hot_share_signed']]
    assert hot.unit.is_unique
    unit = unit.merge(hot, on='unit', how='left', validate='many_to_one')
    return bylocation, unit

def hot_strata(unit):
    """Equal-location summaries of signed error by within-cohort hot-share tertile."""
    u = unit[unit.schedule.eq('stagger') & unit.hot_share_signed.notna()].copy()
    edges = u[u.method.eq('JointGP') & u.output.eq('point')].hot_share_signed.quantile([1/3, 2/3]).to_numpy()
    u['hot_tertile'] = np.select([u.hot_share_signed <= edges[0], u.hot_share_signed <= edges[1]],
                                 ['Low', 'Middle'], 'High')
    rows = []
    for (method, output, tert), g in u.groupby(['method', 'output', 'hot_tertile']):
        locmed = g.groupby('location').signed_percent.median()
        med, lo, hi = bootstrap(locmed.values)
        rows.append(dict(method=method, output=output, hot_tertile=tert, location_median=med,
                         ci_low=lo, ci_high=hi, n_locations=len(locmed), n_unit_years=len(g),
                         pooled_unit_median=float(g.signed_percent.median()),
                         tertile_edges=f'{edges[0]:.4f};{edges[1]:.4f}'))
    # Rank association, JointGP full point output.
    j = u[u.method.eq('JointGP') & u.output.eq('point')]
    from scipy.stats import spearmanr
    rho, p = spearmanr(j.hot_share_signed, j.signed_percent)
    within = [spearmanr(g.hot_share_signed, g.signed_percent)[0] for _, g in j.groupby('location') if len(g) > 4]
    assoc = dict(pooled_spearman_rho=float(rho), pooled_p=float(p), n_unit_years=len(j),
                 location_median_rho=float(np.median(within)), n_locations=len(within),
                 negative_location_rho=int(np.sum(np.asarray(within) < 0)))
    return pd.DataFrame(rows), assoc

def main():
    loc = location_table()
    contrasts, diffs = matched_contrasts(loc)
    contrasts.to_csv(OUT/'matched_paired_contrasts.csv', index=False)
    diffs.to_csv(OUT/'matched_location_differences.csv', index=False)
    loo = leave_one_out(diffs); loo.to_csv(OUT/'leave_one_location_out.csv', index=False)
    bylocation, unit = budget_tables()
    bylocation.to_csv(OUT/'budget_signed_error_by_location.csv', index=False)
    unit.to_csv(OUT/'budget_signed_error_unit_year.csv', index=False)
    strata, assoc = hot_strata(unit)
    strata.to_csv(OUT/'budget_signed_error_by_hot_tertile.csv', index=False)
    # Consistency checks against the manuscript's saved numbers.
    s = pd.read_csv(V9/'summary.csv').set_index(['schedule', 'method'])
    j = bylocation.query("schedule=='stagger' and method=='JointGP' and output=='point'")
    assert np.isclose(j.budget_bias.median(), s.loc[('stagger', 'JointGP'), 'budget_bias'], atol=1e-6)
    inter = contrasts.query("contrast.str.startswith('Interaction') and metric=='R2_slog_common'").iloc[0]
    record = dict(inputs={str(p.relative_to(ROOT)): sha(p) for p in SOURCES}, code_sha256=sha(__file__),
                  seed=SEED, n_bootstrap=NBOOT, model_fitting=False, inference=False,
                  interaction_slog_median=inter['median'], hot_share_association=assoc,
                  note='Advantage sign: positive favours JointGP for every metric (error metrics reversed).')
    (OUT/'analysis_record.json').write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
    print(contrasts[contrasts.schedule.isin(['stagger', 'stagger-sync'])].round(4).to_string())
    print(loo.groupby(['contrast', 'metric']).agg(min=('median_without', 'min'), max=('median_without', 'max'),
          full=('full_median', 'first'), kmin=('favours_JointGP', 'min')).round(4).to_string())
    print(j[['location', 'budget_signed_percent', 'mass_ratio_percent', 'budget_bias']].round(2).to_string())
    print(strata.round(2).to_string()); print(assoc)

if __name__ == '__main__':
    main()
