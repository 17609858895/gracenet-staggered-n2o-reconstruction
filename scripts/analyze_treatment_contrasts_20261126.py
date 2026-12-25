"""2026-11-26 analyses from saved results only (no fitting, no inference).

1. Preservation of between-treatment window-budget differences within matched site-years.
   Treatment budgets are the mean window budget of the units sharing a treatment identifier
   in a site-year. For every pair of treatments, the reconstructed difference is compared with
   the reference difference: sign agreement (%), relative contrast error
   100 * sum|dhat - d| / sum|d| and the least-squares slope of dhat on d (1 = differences kept,
   < 1 = differences shrunk). Values are summarized by the median over the 20 allocations, the
   median over site-years in each location and the median over the seven locations. Paired
   location contrasts use the location bootstrap (seed 20261018, 20,000 draws) and exact
   two-sided sign tests, as in the matched-contrast analysis.
2. Relative monitoring cost C = c_v D + c_m M of each schedule, with D sampling dates and M
   flux measurements per site-year, expressed relative to synchronized sampling for visit-to-
   measurement cost ratios r = c_v / c_m.

3. Sensitivity of the treatment metrics to the flux output (point, Gaussian mean, smearing).

Inputs: results/cross_unit_design_20261017_r2/all_runs.parquet (point output), sampling_costs.csv and
results/v6_output_scope_20261017/all_runs.parquet (three outputs for the three GP methods).
"""
from __future__ import annotations
import hashlib, json
from math import comb
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / 'results/cross_unit_design_20261017_r2'
V6 = ROOT / 'results/v6_output_scope_20261017'
OUT = ROOT / 'results/treatment_contrasts_20261126'
OUT.mkdir(parents=True, exist_ok=True)
SEED, NBOOT = 20261018, 20000
LOCS = [1, 2, 3, 5, 6, 8, 13]
RATIOS = [1, 2, 5, 10, 20]
# +1: larger is better; -1: smaller is better. Slopes stayed at or below one, so a larger slope means less compression.
# Sign agreement is reported descriptively because location medians are tied for most configurations.
METRICS = {'contrast_error': -1, 'contrast_slope': 1}
CONTRASTS = [  # (label, (schedule A, method A), (schedule B, method B))
    ('Fully staggered Joint GP vs fully staggered Independent GP', ('stagger', 'JointGP'), ('stagger', 'IndependentGP')),
    ('Fully staggered Joint GP vs fully staggered JointNoBorrow', ('stagger', 'JointGP'), ('stagger', 'JointNoBorrow')),
    ('Fully staggered Joint GP vs synchronized Dense-cohort GP', ('stagger', 'JointGP'), ('sync', 'V4_GP')),
    ('Fully staggered Joint GP vs synchronized LIN', ('stagger', 'JointGP'), ('sync', 'LIN')),
    ('20-date Joint GP vs synchronized Dense-cohort GP', ('stagger20', 'JointGP'), ('sync', 'V4_GP')),
    ('Synchronized Joint GP vs synchronized Independent GP', ('sync', 'JointGP'), ('sync', 'IndependentGP')),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bootstrap(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    draws = np.random.default_rng(SEED).choice(x, (NBOOT, len(x)), replace=True)
    lo, hi = np.quantile(np.median(draws, axis=1), [.025, .975])
    return float(np.median(x)), float(lo), float(hi)


def sign_test(k, n):
    tail = sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def pair_metrics(b, p):
    i, j = np.triu_indices(len(b), 1)
    d, dh = b[i] - b[j], p[i] - p[j]
    nz = d != 0
    return dict(sign_agreement=100 * float(np.mean(np.sign(dh[nz]) == np.sign(d[nz]))),
                contrast_error=100 * float(np.sum(np.abs(dh - d)) / np.sum(np.abs(d))),
                contrast_slope=float(np.sum(dh * d) / np.sum(d * d)), n_pairs=int(len(d)))


def treatment_tables(runs):
    r = runs.copy()
    r['treatment'] = r.unit.str.split('|').str[2]
    tb = r.groupby(['group', 'location', 'rep', 'schedule', 'method', 'treatment'], as_index=False)[
        ['reference_budget', 'pred_budget']].mean()
    rows = []
    for key, g in tb.groupby(['group', 'location', 'rep', 'schedule', 'method'], sort=False):
        rows.append(dict(zip(['group', 'location', 'rep', 'schedule', 'method'], key), n_treatments=len(g),
                         **pair_metrics(g.reference_budget.to_numpy(), g.pred_budget.to_numpy())))
    rep = pd.DataFrame(rows)
    sy = rep.groupby(['group', 'location', 'schedule', 'method'], as_index=False).agg(
        n_treatments=('n_treatments', 'first'), n_pairs=('n_pairs', 'first'), sign_agreement=('sign_agreement', 'median'),
        contrast_error=('contrast_error', 'median'), contrast_slope=('contrast_slope', 'median'))
    loc = sy.groupby(['location', 'schedule', 'method'], as_index=False).agg(
        site_years=('group', 'nunique'), treatment_pairs=('n_pairs', 'sum'), sign_agreement=('sign_agreement', 'median'),
        contrast_error=('contrast_error', 'median'), contrast_slope=('contrast_slope', 'median'))
    assert sorted(loc.location.unique()) == LOCS
    summ = loc.groupby(['schedule', 'method'], as_index=False).agg(
        n_locations=('location', 'nunique'), site_years=('site_years', 'sum'), treatment_pairs=('treatment_pairs', 'sum'),
        sign_agreement=('sign_agreement', 'median'), contrast_error=('contrast_error', 'median'),
        contrast_slope=('contrast_slope', 'median'))
    return rep, sy, loc, summ


def contrasts(loc):
    s = loc.set_index(['schedule', 'method', 'location']).sort_index()
    rows, diffs = [], []
    jobs = [(lab, a, b) for lab, a, b in CONTRASTS]
    for metric, sgn in METRICS.items():
        for lab, a, b in jobs:
            d = sgn * (s.loc[a][metric] - s.loc[b][metric]).sort_index()
            rows.append(summary(d, lab, metric))
            diffs += [dict(contrast=lab, metric=metric, location=int(l), advantage_A=float(v)) for l, v in d.items()]
        ji = lambda sch: sgn * (s.loc[(sch, 'JointGP')][metric] - s.loc[(sch, 'IndependentGP')][metric])
        d = (ji('stagger') - ji('sync')).sort_index()
        lab = 'Design-by-borrowing interaction (Joint - Independent GP, full staggering minus synchronization)'
        rows.append(summary(d, lab, metric))
        diffs += [dict(contrast=lab, metric=metric, location=int(l), advantage_A=float(v)) for l, v in d.items()]
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def summary(d, label, metric):
    med, lo, hi = bootstrap(d.values)
    k, ties = int((d > 0).sum()), int((d == 0).sum())
    return dict(contrast=label, metric=metric, direction='Positive favours the first configuration', median=med,
                ci_low=lo, ci_high=hi, n_locations=len(d), favours_first=k, ties=ties, sign_test_p=sign_test(k, len(d) - ties))


def relative_cost(costs):
    c = costs.groupby(['group', 'location', 'schedule'], as_index=False).agg(units=('units', 'first'), measurements=('labels', 'first'),
                                                                              dates=('visits', 'first'), n_dates=('visits', 'nunique'))
    assert c.n_dates.max() == 1, 'date counts differ across allocations'
    sync = c[c.schedule.eq('sync')].set_index('group')
    rows = []
    for _, r in c.iterrows():
        s = sync.loc[r.group]
        assert s.measurements == r.measurements
        for ratio in RATIOS:
            rows.append(dict(group=r.group, location=r.location, schedule=r.schedule, units=r.units, measurements=r.measurements,
                             dates=r.dates, visit_to_measurement_cost_ratio=ratio,
                             relative_cost=(ratio * r.dates + r.measurements) / (ratio * s.dates + s.measurements)))
    sy = pd.DataFrame(rows)
    summ = sy.groupby(['schedule', 'visit_to_measurement_cost_ratio'], as_index=False).relative_cost.agg(
        site_years='count', median='median', minimum='min', maximum='max')
    return sy, summ


def main():
    runs = pd.read_parquet(IN / 'all_runs.parquet')
    assert runs.groupby(['unit', 'rep', 'schedule', 'method']).size().max() == 1
    rep, sy, loc, summ = treatment_tables(runs)
    ctr, diffs = contrasts(loc)
    v6 = pd.read_parquet(V6 / 'all_runs.parquet')
    point = v6[v6.output.eq('point')].merge(runs, on=['unit', 'rep', 'schedule', 'method'], suffixes=('', '_cu'))
    assert len(point) == len(v6) // 3 and float((point.pred_budget - point.pred_budget_cu).abs().max()) < 1e-6
    outs = []
    for o, g in v6.groupby('output'):
        s = treatment_tables(g)[3]
        s.insert(0, 'output', o)
        outs.append(s)
    out_sens = pd.concat(outs, ignore_index=True)
    costs = pd.read_csv(IN / 'sampling_costs.csv')
    cost_sy, cost_summ = relative_cost(costs)
    for name, df in [('allocation_metrics', rep), ('site_year_metrics', sy), ('location_metrics', loc), ('summary', summ),
                     ('paired_contrasts', ctr), ('paired_location_differences', diffs), ('relative_cost_site_years', cost_sy),
                     ('relative_cost_summary', cost_summ), ('output_sensitivity', out_sens)]:
        df.to_csv(OUT / f'{name}.csv', index=False)
    meta = dict(created='2026-11-26', model_fitting=False, inference=False, seed=SEED, n_bootstrap=NBOOT,
                inputs={str(p.relative_to(ROOT)): sha(p) for p in [IN / 'all_runs.parquet', IN / 'sampling_costs.csv', V6 / 'all_runs.parquet']},
                script=str(Path(__file__).relative_to(ROOT)), script_sha256=sha(__file__))
    (OUT / 'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    pd.set_option('display.width', 220)
    print(summ.round(3).to_string())
    print(ctr.round(4).to_string())
    print(cost_summ.round(3).to_string())


if __name__ == '__main__':
    main()
