"""Exploratory external test of frozen GRACEnet GP parameters (2026-10-21).

Protocol is written to results/external_validation_20261021/protocol.json BEFORE
evaluation and is asserted unchanged on rerun. No parameter is fitted on the
external data. Primary: KBS LTER (16 plots, weekly-monthly chambers). Secondary:
EFELE daily automated chambers (2 treatments) for between-sampling-date accuracy.
"""
from __future__ import annotations
import hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

ROOT = Path(__file__).resolve().parents[1]
ML = ROOT.parent
OUT = ROOT / 'results/external_validation_20261021'
GPDIR = ROOT / 'results/cross_unit_design_20261017_r2'
KBS = ML / '美国凯洛格生物站土壤氧化亚氮排放_2003-2019/Dhaliwal_et_al_2024_JEQ_Data.xlsx'
EFELE = ML / '法国农田土壤氧化亚氮日排放/00_原始数据/EJPSoil-WP4 - N2O Flux Database/Field data - SOERE-PRO EFELE/EFELE_DailyN2Ofluxes_2013-2021.csv'
FOLDS = [1, 2, 3, 5, 6, 8, 13]
SEED, REPS, NBOOT = 20261021, 20, 20000
SCHEDULES = ['sync', 'stagger']
METHODS = ['LIN', 'IndependentGP', 'JointNoBorrow', 'JointGP']

PROTOCOL = dict(
    status='Exploratory external test; protocol frozen before any external evaluation.',
    parameters='Element-wise median of the 7 saved outer-fold JointGP (and IndependentGP) parameter sets from cross_unit_design_20261017_r2; nothing fitted on external data. Per-fold sensitivity also reported.',
    mean_function='HGB prior unavailable externally. GP mean = mean of counted signed-log supports of ALL units in the site-year under the evaluated schedule (identical for every GP method); offset/slope of the frozen mean are not used.',
    transform='z = sign(F) ln(1+|F|), F in g N2O-N ha-1 d-1 (same units as GRACEnet).',
    kbs=dict(unit='trt x rep plot (16) per calendar year', k=4,
             strata='Site-year sampling dates (dates with any observation) split into k contiguous rank strata.',
             sync='One randomly chosen date per stratum shared by all units; a unit without an observation on that date uses its own nearest observed date in the same stratum.',
             stagger='Units randomly permuted round-robin across the stratum dates; unavailable dates fall back to the nearest own observed date in the stratum.',
             query='Own observed dates not used as support under EITHER schedule (common query); unit-years with <2 query dates excluded.'),
    efele=dict(unit='2 treatment means (pig slurry, ammonium nitrate) per calendar year', k=10,
               eligibility='Years with >=60 days on which both treatments have fluxes; grid = those days.',
               sync='One shared random day per stratum (10 strata).', stagger='The two units use different random days within each stratum.',
               query='All other grid days not used as support under either schedule (daily reference).'),
    reps=REPS, seed=SEED,
    endpoint='Primary: site-year pooled common-query signed-log R2 (all units in the site-year pooled per allocation), median over allocations, then median over site-years. Also raw R2 and signed-log MAE. Paired site-year contrasts with percentile bootstrap (20,000) and exact sign test.',
    decision_rule='External support for the paper claim if, in KBS under full staggering, JointGP minus IndependentGP signed-log R2 has paired median >0 with 95% interval excluding 0 AND the stagger-minus-sync interaction is >0. Otherwise the external test is reported to the author as not supporting and is not added to the manuscript.',
)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def slog(x): return np.sign(x) * np.log1p(np.abs(x))
def inverse(x): return np.sign(x) * np.expm1(np.abs(x))
def seed_for(text): return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)

def frozen_parameters():
    out = {}
    for name in ['JointGP', 'IndependentGP']:
        per = pd.DataFrame([json.loads((GPDIR / f'outer_{f}/{name}_parameters.json').read_text()) for f in FOLDS], index=FOLDS)
        out[name] = {k: float(v) for k, v in per.median().items()}
        out[name + '_folds'] = per
    return out

def covariance(t1, u1, t2, u2, p, no_borrow=False):
    dist = np.abs(t1[:, None] - t2[None, :]); same = u1[:, None] == u2[None, :]
    rs = math.sqrt(3) * dist / p['ell_shared']; rp = math.sqrt(3) * dist / p['ell_private']
    cov = p['shared'] ** 2 * (1 + rs) * np.exp(-rs) + (p['private'] ** 2 * (1 + rp) * np.exp(-rp) + p['intercept'] ** 2) * same
    return cov * same if no_borrow else cov

def gp_predict(T, U, Z, S, Q, p, mu, no_borrow=False):
    """T,U,Z arrays of all nodes; S support idx; Q query idx; scalar mean mu."""
    ks = covariance(T[S], U[S], T[S], U[S], p, no_borrow) + (p['noise'] ** 2 + 1e-6) * np.eye(len(S))
    cross = covariance(T[Q], U[Q], T[S], U[S], p, no_borrow)
    return mu + cross @ cho_solve(cho_factor(ks, lower=True), Z[S] - mu)

# ---------------- data ----------------
def kbs_tasks():
    d = pd.read_excel(KBS, 'Data')
    d['Date'] = pd.to_datetime(d.Date, format='%Y_%m_%d'); d['unit'] = d.trt + '_' + d.rep
    d = d.groupby(['unit', 'Date'], as_index=False).N2O.mean(); d['year'] = d.Date.dt.year
    tasks = []
    for y, g in d.groupby('year'):
        dates = np.array(sorted(pd.Timestamp(x) for x in g.Date.unique()), dtype=object)
        units = sorted(g.unit.unique())
        obs = {u: dict(zip(g[g.unit == u].Date, g[g.unit == u].N2O)) for u in units}
        tasks.append(dict(group=f'KBS|{y}', dates=dates, units=units, obs=obs, k=4))
    return tasks

def efele_tasks():
    d = pd.read_csv(EFELE, encoding='utf-8-sig', encoding_errors='replace').iloc[1:]
    d['Date'] = pd.to_datetime(d.Date, format='%d.%m.%Y', errors='coerce')
    cols = {'PigSlurry': 'N2O_PigSlurry_mean', 'AmmoniumNitrate': 'N2O_AmmoniumNitrate_mean'}
    for c in cols.values(): d[c] = pd.to_numeric(d[c], errors='coerce').replace(-9999, np.nan)
    d = d.dropna(subset=['Date'] + list(cols.values())); d['year'] = d.Date.dt.year
    tasks = []
    for y, g in d.groupby('year'):
        if len(g) < 60: continue
        dates = np.array(sorted(pd.Timestamp(x) for x in g.Date), dtype=object)
        obs = {u: dict(zip(g.Date, g[c])) for u, c in cols.items()}
        tasks.append(dict(group=f'EFELE|{y}', dates=dates, units=list(cols), obs=obs, k=10))
    return tasks

def contexts(task, rep):
    """Returns {schedule: {unit: [support dates]}} using only availability."""
    rng = np.random.default_rng(seed_for(f'{SEED}|{task["group"]}|{rep}'))
    strata = np.array_split(task['dates'], task['k'])
    units = task['units']; out = {s: {u: [] for u in units} for s in SCHEDULES}
    for b in strata:
        order = rng.permutation(b); uorder = rng.permutation(len(units))
        for s in SCHEDULES:
            for rank, ui in enumerate(uorder):
                u = units[ui]; target = order[0] if s == 'sync' else order[rank % len(order)]
                avail = [dt for dt in b if dt in task['obs'][u]]
                if not avail: continue
                pick = target if target in task['obs'][u] else min(avail, key=lambda dt: abs(dt - target))
                out[s][u].append(pick)
    return out

def evaluate(tasks, pars, label):
    rows = []
    for task in tasks:
        units = task['units']; t0 = task['dates'][0]
        for rep in range(REPS):
            ctx = contexts(task, rep)
            # node table
            T, U, Z, Y, D = [], [], [], [], []
            for ui, u in enumerate(units):
                for dt, f in sorted(task['obs'][u].items()):
                    T.append((pd.Timestamp(dt) - pd.Timestamp(t0)).days); U.append(ui); Z.append(slog(f)); Y.append(f); D.append(dt)
            T, U, Z, Y, D = map(np.asarray, (T, U, Z, Y, D))
            union = {u: set(ctx['sync'][u]) | set(ctx['stagger'][u]) for u in units}
            Q = np.array([i for i in range(len(T)) if D[i] not in union[units[U[i]]]])
            keep_units = [ui for ui, u in enumerate(units) if np.sum(U[Q] == ui) >= 2]
            Q = Q[np.isin(U[Q], keep_units)]
            if len(Q) < 4: continue
            for s in SCHEDULES:
                S = np.array([i for i in range(len(T)) if D[i] in set(ctx[s][units[U[i]]])])
                mu = float(np.mean(Z[S]))
                preds = {}
                for name, p, nb in [('IndependentGP', pars['IndependentGP'], False), ('JointGP', pars['JointGP'], False), ('JointNoBorrow', pars['JointGP'], True)]:
                    preds[name] = gp_predict(T, U, Z, S, Q, p, mu, nb)
                lin = np.empty(len(Q))
                for j, i in enumerate(Q):
                    ss = S[U[S] == U[i]]; o = np.argsort(T[ss]); lin[j] = np.interp(T[i], T[ss][o], Y[ss][o])
                preds['LIN'] = slog(lin)
                for m, pz in preds.items():
                    z, y = Z[Q], Y[Q]
                    r2s = 1 - np.sum((z - pz) ** 2) / np.sum((z - z.mean()) ** 2)
                    r2r = 1 - np.sum((y - inverse(pz)) ** 2) / np.sum((y - y.mean()) ** 2)
                    rows.append(dict(dataset=label, group=task['group'], rep=rep, schedule=s, method=m, n_query=len(Q), n_support=len(S),
                                     n_dates=len(np.unique(D[S])), R2_slog=r2s, R2_raw=r2r, MAE_slog=float(np.mean(np.abs(z - pz)))))
    return pd.DataFrame(rows)

def boot(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    dr = np.random.default_rng(SEED).choice(x, (NBOOT, len(x)), replace=True)
    lo, hi = np.quantile(np.median(dr, axis=1), [.025, .975])
    k = int((x > 0).sum()); n = int((x != 0).sum())
    from math import comb
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n)
    return dict(median=float(np.median(x)), ci_low=float(lo), ci_high=float(hi), n=len(x), positive=k, sign_p=p)

def summarise(runs):
    sy = runs.groupby(['dataset', 'group', 'schedule', 'method'])[['R2_slog', 'R2_raw', 'MAE_slog']].median().reset_index()
    summ = sy.groupby(['dataset', 'schedule', 'method'])[['R2_slog', 'R2_raw', 'MAE_slog']].median().reset_index()
    cons = []
    for ds, g in sy.groupby('dataset'):
        w = g.pivot_table(index='group', columns=['schedule', 'method'], values=['R2_slog', 'R2_raw'])
        for metric in ['R2_slog', 'R2_raw']:
            for s in SCHEDULES:
                for comp in ['IndependentGP', 'JointNoBorrow', 'LIN']:
                    cons.append(dict(dataset=ds, metric=metric, contrast=f'{s}: JointGP - {comp}', **boot(w[(metric, s, 'JointGP')] - w[(metric, s, comp)])))
            inter = (w[(metric, 'stagger', 'JointGP')] - w[(metric, 'stagger', 'IndependentGP')]) - (w[(metric, 'sync', 'JointGP')] - w[(metric, 'sync', 'IndependentGP')])
            cons.append(dict(dataset=ds, metric=metric, contrast='interaction (stagger-sync)', **boot(inter)))
            cons.append(dict(dataset=ds, metric=metric, contrast='JointGP: stagger - sync', **boot(w[(metric, 'stagger', 'JointGP')] - w[(metric, 'sync', 'JointGP')])))
    return sy, summ, pd.DataFrame(cons)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    proto = dict(PROTOCOL, inputs={str(p.relative_to(ML)): sha(p) for p in [KBS, EFELE]},
                 gp_parameter_files={f'outer_{f}': sha(GPDIR / f'outer_{f}/JointGP_parameters.json') for f in FOLDS})
    pf = OUT / 'protocol.json'
    if pf.exists():
        assert json.loads(pf.read_text(encoding='utf-8')) == proto, 'Protocol changed after freezing; use a new directory.'
    else:
        pf.write_text(json.dumps(proto, indent=2, ensure_ascii=False), encoding='utf-8')
    pars = frozen_parameters()
    pd.DataFrame({k: v for k, v in pars.items() if not k.endswith('_folds')}).to_csv(OUT / 'frozen_median_parameters.csv')
    runs = pd.concat([evaluate(kbs_tasks(), pars, 'KBS'), evaluate(efele_tasks(), pars, 'EFELE')], ignore_index=True)
    runs.to_csv(OUT / 'runs.csv', index=False)
    sy, summ, cons = summarise(runs)
    sy.to_csv(OUT / 'site_year_metrics.csv', index=False); summ.to_csv(OUT / 'summary.csv', index=False); cons.to_csv(OUT / 'paired_contrasts.csv', index=False)
    # per-fold sensitivity for the primary KBS contrast
    sens = []
    for f in FOLDS:
        pf_ = {'JointGP': pars['JointGP_folds'].loc[f].to_dict(), 'IndependentGP': pars['IndependentGP_folds'].loc[f].to_dict()}
        r = evaluate(kbs_tasks(), pf_, 'KBS'); s_, _, c_ = summarise(r)
        for _, row in c_[c_.metric.eq('R2_slog')].iterrows(): sens.append(dict(fold=f, **row.to_dict()))
    pd.DataFrame(sens).to_csv(OUT / 'kbs_per_fold_sensitivity.csv', index=False)
    pd.set_option('display.width', 220)
    print(summ.round(3).to_string()); print(cons.round(3).to_string())
    print(pd.DataFrame(sens).query("contrast in ['stagger: JointGP - IndependentGP','interaction (stagger-sync)']")[['fold', 'contrast', 'median', 'ci_low', 'ci_high', 'positive', 'n']].round(3).to_string())

if __name__ == '__main__':
    main()
