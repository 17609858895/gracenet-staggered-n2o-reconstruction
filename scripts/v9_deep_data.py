"""Frozen data adapter for location-held-out SAITS/BRITS comparisons.

No GP training or inference is imported here. All inference inputs are built
from the saved, counted supports, never from unselected response values.
"""
from pathlib import Path
import hashlib, json, platform, sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/cross_unit_design_20261017_r2'
PRIOR = ROOT / 'results/benchmark20_20261017/learned_event_gp'
OUT = ROOT / 'results/v9_deep_baselines_20261019'
Y = 'N2O gN/ha/d'
LOCATIONS = [1, 2, 3, 5, 6, 8, 13]
SCHEDULES = ['sync', 'stagger20', 'stagger']
METHODS = ['SAITS', 'BRITS', 'BRITS_MIT']
SEED, K, REPS = 20261018, 10, 20
STEPS, BATCH, LR = 600, 4, .001

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   default=str), encoding='utf-8')

def slog(y):
    return np.sign(y) * np.log1p(np.abs(y))

def inverse(z):
    return np.sign(z) * np.expm1(np.abs(z))

def weights(t):
    w = np.zeros(len(t)); dt = np.diff(t)
    w[:-1] += dt / 2; w[1:] += dt / 2
    return w

def score(y, p):
    den = np.square(y - y.mean()).sum()
    return dict(R2=float(1 - np.square(y-p).sum()/den) if den > 0 else np.nan,
                RMSE=float(np.sqrt(np.square(y-p).mean())),
                MAE=float(np.abs(y-p).mean()))

def load_tasks(outer):
    d = pd.read_parquet(BASE/'data.parquet')
    c = pd.read_parquet(BASE/'contexts.parquet')
    ip_path = PRIOR/f'outer_{outer}/inner_oof_predictions.parquet'
    prov_path = PRIOR/f'outer_{outer}/inner_prior_provenance.json'
    ip = pd.read_parquet(ip_path).set_index('row_id')
    prov = json.loads(prov_path.read_text(encoding='utf-8'))
    assert prov['outer'] == outer and prov['disjoint_location_assertions_passed']
    for fit in prov['fits']:
        assert outer not in fit['train_locations'] + fit['validation_locations']
        assert not set(fit['train_locations']) & set(fit['validation_locations'])
    tasks = []
    for group, g in d.groupby('group', sort=True):
        g = g.sort_values(['u', 'j']); m = g.u.nunique(); n = g.j.nunique()
        loc = int(g.location_group.iloc[0]); y = g[Y].to_numpy().reshape(m, n)
        if loc == outer:
            prior = g.outer_prior.to_numpy().reshape(m, n)
        else:
            assert set(g.row_id) <= set(ip.index)
            assert np.array_equal(ip.loc[g.row_id, Y].to_numpy(), g[Y].to_numpy())
            prior = ip.loc[g.row_id, 'inner_prior'].to_numpy().reshape(m, n)
        t = (g[g.u.eq(0)].Date-g.Date.min()).dt.days.to_numpy(float)
        ids = g.row_id.to_numpy().reshape(m, n)
        ctx = {}
        cg = c[c.group.eq(group)]
        for rep in range(REPS):
            ctx[rep] = {}
            for sch in SCHEDULES:
                part = cg[cg.rep.eq(rep) & cg.schedule.eq(sch)].sort_values(['u','j'])
                a = part.j.to_numpy().reshape(m, K)
                assert np.array_equal(part.row_id.to_numpy(), ids[np.arange(m)[:,None], a].ravel())
                ctx[rep][sch] = a
        tasks.append(dict(group=group, location=loc, m=m, n=n, time=t,
                          w=weights(t), row_id=ids, y=y, z=slog(y), prior=prior,
                          units=g.drop_duplicates('u').unit.tolist(), contexts=ctx))
    tr = [t for t in tasks if t['location'] != outer]
    te = [t for t in tasks if t['location'] == outer]
    assert sorted({t['location'] for t in tr}) == [l for l in LOCATIONS if l != outer]
    assert all(t['location'] == outer for t in te)
    return tr, te

def scaler(tasks):
    residual = np.concatenate([(t['z']-t['prior']).ravel() for t in tasks])
    return dict(mean=float(residual.mean()), std=float(residual.std()),
                nodes=len(residual), locations=sorted({t['location'] for t in tasks}))

def make_input(task, support, scale, positions, max_t=94, max_d=36, training=False):
    """Place active units in slots. Only explicitly selected y enters x."""
    m, n = task['m'], task['n']; pos = np.asarray(positions, int)
    assert len(pos) == m and len(np.unique(pos)) == m
    x = np.zeros((max_t, max_d), np.float32)
    mask = np.zeros_like(x); valid = np.zeros_like(x)
    valid[:n, pos] = 1
    for u in range(m):
        j = support[u]
        x[j, pos[u]] = ((task['z'][u, j] - task['prior'][u, j] - scale['mean']) / scale['std']).astype(np.float32)
        mask[j, pos[u]] = 1
    times = np.full(max_t, task['time'][-1], np.float32)
    times[:n] = task['time']
    result = dict(x=x, mask=mask, valid_mask=valid, times=times)
    if training:
        truth = np.zeros_like(x)
        truth[:n, pos] = ((task['z']-task['prior']-scale['mean'])/scale['std']).T
        result.update(truth=truth, holdout_mask=valid-mask)
    return result

def episodes(tasks, outer, max_d=36):
    """One fixed location-balanced episode stream shared by all three models."""
    rng = np.random.default_rng(SEED+outer)
    byloc = {l: [i for i,t in enumerate(tasks) if t['location']==l]
             for l in sorted({t['location'] for t in tasks})}
    records=[]
    for step in range(STEPS):
        for b in range(BATCH):
            loc = int(rng.choice(list(byloc)))
            ix = int(rng.choice(byloc[loc])); task=tasks[ix]
            records.append(dict(step=step, batch=b, task_index=ix, group=task['group'],
                                location=loc, rep=int(rng.integers(REPS)),
                                schedule=SCHEDULES[int(rng.integers(3))],
                                positions=rng.choice(max_d, task['m'], replace=False).tolist()))
    return records

def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    d=pd.read_parquet(BASE/'data.parquet')
    dims=d.groupby('group').agg(m=('u','nunique'),n=('j','nunique'))
    assert dims.m.max()==36 and dims.n.max()==94
    cfg=dict(seed=SEED, locations=LOCATIONS, k=K, repetitions=REPS,
      schedules=SCHEDULES, methods=METHODS, max_time_rows=94, max_unit_slots=36,
      steps=STEPS,batch=BATCH,lr=LR,weight_decay=.0001,gradient_clip=5.,
      dtype='float32',device='cpu',torch_threads=1,
      architecture=dict(SAITS=dict(d_model=32,n_heads=2,n_layers=1,d_ff=64,dropout=.1),
                        BRITS=dict(hidden_size=32),BRITS_MIT=dict(hidden_size=32,mit_weight=1.)),
      train='Same six eligible outer-training locations and nested inner-OOF HGB priors as original GP. Location-balanced site-year episodes, exact saved 10-support contexts, three schedules mixed, fixed 600 updates. No outer model selection, early stopping, hyperparameter search or held-out calibration.',
      preprocessing='One residual mean/std fitted to all outer-training nodes only. Signed-log residual to frozen HGB prior; no per-unit all-year target summary at test. Real site-year common-date rank grid, not invented daily observations. Metadata-only maxima define padding.',
      channels='All active units jointly imputed. Each training episode randomly places/permutates units among all 36 slots, including slots31-36. Test uses saved u order in firstm slots. No learned physical/unit-ID meaning; augmentation does not guarantee exact permutation invariance.',
      time='SAITS uses canonical date-rank sinusoidal positions; unequal calendar intervals remain a limitation. BRITS temporal decay uses actual elapsed calendar days in both directions. Padding is not a target.',
      objectives='SAITS: canonical three-reconstruction ORT + MIT over artificial hidden training nodes. BRITS: canonical reconstruction +0.1 bidirectional consistency. BRITS_MIT: prespecified sensitivity with same BRITS architecture, initialization and episodes, plus hidden-training-node MAE weight1. All three variants retained; no winner selection.',
      inference='Only own and other units selected/counted supports plus archived HGB prior. No test fitting or supervised update. Known support values inserted solely for complete-window budgets. Point signed-log inverse, no output clipping/smearing.',
      evaluation='Exact existing common-unmeasured unit/rep/row_id across all three schedules. 20-support-repeat median per unit -> unit median per location -> seven-location median; pooled results separate. Saved GP results only, never GP inference. Windows are observed-date trapezoidal references, not daily or annual truth.',
      randomness='One training seed per outer model family; 20 repetitions are support allocations, not independent model retrainings. BRITS and BRITS_MIT share initialization and episode stream.',
      status='Frozen before any deep-learning test results. Bounded architecture comparison, not exhaustive optimized state-of-the-art benchmarking.')
    protocol=OUT/'protocol.json'
    if protocol.exists():
        assert json.loads(protocol.read_text(encoding='utf-8'))==cfg, 'Protocol changed: use a new result directory.'
    else:
        dump(protocol,cfg)
    files=[BASE/'data.parquet',BASE/'contexts.parquet',BASE/'sampling_costs.csv',
           BASE/'protocol.json',BASE/'all_runs.parquet',BASE/'location_metrics.csv',
           ROOT/'04_论文设计/论文框架_v8_过程一致性与事件分层_20261018.md',
           ROOT/'figures/v8_current_figures.json']
    for loc in LOCATIONS:
        files.extend((BASE/f'outer_{loc}').glob('*.pt'))
        files.extend([BASE/f'outer_{loc}/query_predictions.parquet',
                      BASE/f'outer_{loc}/runs.parquet',
                      PRIOR/f'outer_{loc}/inner_oof_predictions.parquet',
                      PRIOR/f'outer_{loc}/inner_prior_provenance.json'])
    hashes={str(p.relative_to(ROOT)):sha(p) for p in files}
    hp=OUT/'frozen_inputs_sha256.json'
    if hp.exists(): assert json.loads(hp.read_text(encoding='utf-8'))==hashes
    else: dump(hp,hashes)
    dump(OUT/'environment_prepare.json',dict(python=sys.version,platform=platform.platform(),
          pandas=pd.__version__,numpy=np.__version__,protocol_sha256=sha(protocol)))
    dims.to_csv(OUT/'sequence_dimensions.csv')
    print('FROZEN: 7 outer locations, 3 deep variants, 600 updates; archived GP untouched.',flush=True)

if __name__=='__main__': prepare()
