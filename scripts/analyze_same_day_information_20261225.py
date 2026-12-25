"""Where the gain from other units' measurements arises (saved predictions only; no fitting, no inference).

Each withheld measurement in the common evaluation set is classed by the time between its date and the nearest date on which
ANOTHER unit of the same site-year was measured under the schedule and allocation being evaluated: same day, 1-3, 4-7 or >7 days.
Within each class, signed-log MAE follows the hierarchy of the matched analysis (allocation -> unit -> location medians).
The reduction from borrowing is 100 * (1 - MAE_joint / MAE_comparator) per location; medians across locations carry 95% location-
bootstrap intervals (20,000 draws, seed 20261018). Location-class cells with fewer than MIN_N withheld records are not reported.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument('--cache', default=None); a = ap.parse_args()
IN = ROOT / 'results/cross_unit_design_20261017_r2'; OUT = ROOT / 'results/same_day_information_20261225'; OUT.mkdir(parents=True, exist_ok=True)
C = Path(a.cache) if a.cache else None
LOCS = [1, 2, 3, 5, 6, 8, 13]; COMP = ['IndependentGP', 'JointNoBorrow']; METHODS = ['JointGP'] + COMP + ['SharedInterp', 'V4_GP']; MIN_N = 1000
qp = lambda L: (C / f'q_{L}.parquet') if C else IN / f'outer_{L}/query_predictions.parquet'
d = pd.read_parquet((C or IN) / 'data.parquet')[['row_id', 'group', 'j', 'Date']]
d['day'] = (pd.to_datetime(d.Date) - pd.Timestamp('1990-01-01')).dt.days
day = d.set_index('row_id').day; gd = d.drop_duplicates(['group', 'j']).set_index(['group', 'j']).day
c = pd.read_parquet((C or IN) / 'contexts.parquet')[['group', 'rep', 'schedule', 'j']].drop_duplicates()
c['day'] = gd.loc[pd.MultiIndex.from_frame(c[['group', 'j']])].values
sup = {k: np.sort(g.day.values) for k, g in c.groupby(['group', 'rep', 'schedule'])}
slog = lambda y: np.sign(y) * np.log1p(np.abs(y))
BINS = ['Same day', '1-3 days', '4-7 days', '>7 days']; loc = []
for L in LOCS:
    t = pq.read_table(qp(L), columns=['group', 'unit', 'rep', 'schedule', 'method', 'row_id', 'observed', 'pred_slog'],
                      filters=[('is_common', '=', True), ('method', 'in', METHODS)]).to_pandas()
    w = t.pivot(index=['group', 'unit', 'rep', 'schedule', 'row_id', 'observed'], columns='method', values='pred_slog').reset_index()
    q = w.row_id.map(day).values; gap = np.empty(len(w))
    # a common withheld record is never a selected record of its own unit, so any selected record on its date is another unit's;
    # the nearest selected date can also be the unit's own, so own dates are removed unless shared by another unit
    own = pd.read_parquet((C or IN) / 'contexts.parquet', filters=[('location', '=', L)])
    own['day'] = gd.loc[pd.MultiIndex.from_frame(own[['group', 'j']])].values
    cnt = own.groupby(['group', 'rep', 'schedule', 'day']).unit.nunique()
    od = {k: set(g.day) for k, g in own.groupby(['unit', 'rep', 'schedule'])}
    single = {k: set(g.index.get_level_values('day')) for k, g in cnt[cnt == 1].groupby(level=[0, 1, 2])}
    for (g, u, r, s), ix in w.groupby(['group', 'unit', 'rep', 'schedule']).indices.items():
        sd = sup[(g, r, s)]; drop = od[(u, r, s)] & single.get((g, r, s), set())
        if drop: sd = np.array([x for x in sd if x not in drop])
        p = np.searchsorted(sd, q[ix]); n = len(sd)
        gap[ix] = np.minimum(np.abs(q[ix] - sd[np.clip(p - 1, 0, n - 1)]), np.abs(sd[np.clip(p, 0, n - 1)] - q[ix]))
    z = slog(w.observed.values)
    for m in METHODS: w[m] = np.abs(z - w[m])
    w['bin'] = pd.Categorical(np.select([gap == 0, gap <= 3, gap <= 7], BINS[:3], BINS[3]), BINS)
    h = w.groupby(['schedule', 'bin', 'unit', 'rep'], observed=True)[METHODS].mean().groupby(['schedule', 'bin', 'unit'], observed=True).median() \
         .groupby(['schedule', 'bin'], observed=True).median().reset_index()
    h['n'] = w.groupby(['schedule', 'bin'], observed=True).size().values; h['location'] = L
    h['share'] = h.n / h.groupby('schedule').n.transform('sum'); loc.append(h)
loc = pd.concat(loc, ignore_index=True)
for m in COMP: loc['reduction_vs_' + m] = np.where(loc.n >= MIN_N, 100 * (1 - loc.JointGP / loc[m]), np.nan)
def boot(x):
    x = np.asarray(x.dropna(), float)
    if len(x) < 2: return np.nan, np.nan, np.nan
    m = np.median(np.random.default_rng(20261018).choice(x, (20000, len(x)), replace=True), axis=1); return (float(np.median(x)), *map(float, np.quantile(m, [.025, .975])))
rows = []
tot = loc.groupby('schedule').n.sum()
for (s, b), g in loc.groupby(['schedule', 'bin'], observed=True):
    for m in COMP:
        x = g['reduction_vs_' + m]; md, lo, hi = boot(x)
        rows.append(dict(schedule=s, gap_class=b, comparator=m, n_records=int(g.n.sum()), share_of_records=g.n.sum() / tot[s], n_locations=int(x.notna().sum()),
                         MAE_joint=g.loc[x.notna(), 'JointGP'].median(), MAE_comparator=g.loc[x.notna(), m].median(), reduction_percent=md, ci_low=lo, ci_high=hi, locations_improved=int((x > 0).sum())))
summ = pd.DataFrame(rows)
loc.rename(columns={'V4_GP': 'DenseCohortGP'}).to_csv(OUT / 'location_metrics.csv', index=False); summ.to_csv(OUT / 'summary.csv', index=False)
(OUT / 'metadata.json').write_text(json.dumps(dict(created='2026-12-25', model_fitting=False, inference=False, seed=20261018, n_bootstrap=20000, min_records=MIN_N,
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2))
pd.set_option('display.width', 250); print(summ.round(3).to_string())
