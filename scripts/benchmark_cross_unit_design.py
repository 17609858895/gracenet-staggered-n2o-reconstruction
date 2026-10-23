"""Frozen pilot: synchronized/staggered schedules x independent/joint unit GP.

python scripts/benchmark_cross_unit_design.py --prepare
python scripts/benchmark_cross_unit_design.py --run --workers 2
Uses real common observation dates only; never interprets EU means as chamber counts.
"""
from __future__ import annotations
import os
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key] = '2'
import argparse, concurrent.futures, hashlib, json, math, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from scipy.linalg import cho_factor, cho_solve

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'results/benchmark20_20261017'
OLD = BASE/'learned_event_gp'
OUT = ROOT/'results/cross_unit_design_20261017_r2'
Y = 'N2O gN/ha/d'
SEED, K, REPS, STEPS, BATCH, LR, QCAP = 20261018, 10, 20, 100, 2, .03, 64
SCHEDULES = ['sync','stagger20','stagger']
METHODS = ['LIN','V4_GP','IndependentGP','JointGP','JointNoBorrow','SharedInterp']
torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj): Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def slog(x): return np.sign(x)*np.log1p(np.abs(x))
def inverse(x): return np.sign(x)*np.expm1(np.abs(x))
def seed_for(text): return int(hashlib.sha256(text.encode()).hexdigest()[:8],16)
def weights(t):
    w=np.zeros(len(t));dt=np.diff(t);w[:-1]+=dt/2;w[1:]+=dt/2;return w
def score(y,p):
    sse=np.sum((y-p)**2);sst=np.sum((y-np.mean(y))**2)
    return {'R2':float(1-sse/sst) if sst>0 else np.nan,'RMSE':float(np.sqrt(np.mean((y-p)**2))),'MAE':float(np.mean(np.abs(y-p)))}

def contexts(m,n,group,rep):
    """Label-blind date-rank strata; every unit has exactly one sample per stratum."""
    rng=np.random.default_rng(seed_for(f'{SEED}|{group}|{rep}'))
    bins=np.array_split(np.arange(n),K)
    arrays={k:np.zeros((m,K),dtype=int) for k in SCHEDULES}
    for j,b in enumerate(bins):
        order=rng.permutation(b);unit_order=rng.permutation(m)
        arrays['sync'][:,j]=order[0]
        arrays['stagger20'][unit_order,j]=order[np.arange(m)%min(2,len(b))]
        arrays['stagger'][unit_order,j]=order[np.arange(m)%len(b)]
    return arrays

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    d=pd.read_parquet(BASE/'data.parquet');dense=pd.read_csv(BASE/'dense_units.csv')
    d=d[d.unit.isin(dense.unit)].copy()
    pri=pd.read_parquet(BASE/'HistGradientBoosting/predictions.parquet').set_index('row_id')
    d['outer_prior']=pri.loc[d.row_id,'pred_slog'].to_numpy()
    inventory=[];kept=[];manifest=[];cost=[]
    for (site,year),g in d.groupby(['SiteID','year'],sort=True):
        units=sorted(g.unit.unique());dates=sorted(set.intersection(*[set(g[g.unit.eq(u)].Date) for u in units]))
        span=(dates[-1]-dates[0]).days if dates else 0
        eligible=len(units)>=3 and len(dates)>=30 and span>=120
        group=f'{site}|{year}'
        inventory.append(dict(group=group,site=site,year=int(year),location=int(g.location_group.iloc[0]),units=len(units),common_dates=len(dates),span=span,eligible=eligible))
        if not eligible: continue
        g=g[g.Date.isin(dates)].copy();g['group']=group
        g['u']=g.unit.map({u:i for i,u in enumerate(units)})
        g['j']=g.Date.map({d:j for j,d in enumerate(dates)})
        g=g.sort_values(['u','j']); assert len(g)==len(units)*len(dates)
        assert not g.duplicated(['u','j']).any();kept.append(g)
        ids=g.row_id.to_numpy().reshape(len(units),len(dates))
        for rep in range(REPS):
            ctx=contexts(len(units),len(dates),group,rep)
            for sch,a in ctx.items():
                assert np.all(np.diff(a,axis=1)>0)
                for u in range(len(units)):
                    manifest.extend(dict(group=group,unit=units[u],location=int(g.location_group.iloc[0]),rep=rep,schedule=sch,u=u,j=int(j),row_id=int(ids[u,j])) for j in a[u])
                cost.append(dict(group=group,location=int(g.location_group.iloc[0]),rep=rep,schedule=sch,units=len(units),labels=len(units)*K,visits=len(np.unique(a)),candidate_dates=len(dates)))
            for u in range(len(units)):
                assert len(set(range(len(dates)))-set(np.concatenate([ctx[s][u] for s in SCHEDULES])))>=2
    inventory=pd.DataFrame(inventory);data=pd.concat(kept,ignore_index=True)
    cfg=dict(seed=SEED,k=K,repetitions=REPS,steps=STEPS,batch=BATCH,lr=LR,query_cap=QCAP,mkl_threading_layer='SEQUENTIAL',
      schedules=SCHEDULES,methods=METHODS,locations=sorted(map(int,data.location_group.unique())),
      groups=data.group.nunique(),units=data.unit.nunique(),rows=len(data),
      scientific_unit='Site x EU x Treatment x calendar year; some EU IDs are treatment aggregates. A selected unit-day is NOT a verified single chamber operation.',
      eligibility='Existing dense units; site-years with >=3 units and >=30 dates observed for EVERY included unit and span >=120 days. Eligibility uses availability, never flux values.',
      schedules_definition='Split sorted COMMON real dates into 10 contiguous date-rank strata (not equal calendar bins). Sync takes one shared date/stratum. stagger20 balances units across up to 2 dates/stratum. stagger balances units across all available dates/stratum. Exactly 10 observations/unit in every arm. No label-adaptive sampling.',
      comparison='Full 3x6 factorial. Primary endpoint common-unmeasured rows per unit across ALL 3 schedules, identical labels for methods within a schedule. Also native unmeasured metrics and complete-window reference budgets. Cross-unit support at a target query date is legitimate only if selected and counted.',
      train='Each outer location entirely excluded. Reuse verified 3-inner-location-group HGB priors from earlier pilot. Two GP models trained with same balanced location/site-year episodes, mixed schedules, fixed 100 Adam steps, 2 episodes/step. Query cap64 selected without labels for training joint NLL. No outer tuning.',
      kernel='Joint covariance a_shared^2 Matern32(t,tprime;ell_shared) + delta(unit,unitprime)*(a_private^2 Matern32(t,tprime;ell_private)+b^2). IndependentGP sets shared amplitude to zero and fits its own parameters. JointNoBorrow keeps learned joint within-unit marginal covariance but zeroes ALL between-unit covariances at inference.',
      mean='Global bounded intercept + positive bounded slope times strictly nested HGB prior. All local unit offsets/temporal states inferred ONLY from selected supports.',
      control='V4_GP uses saved stationary_nll hyperparameters, refits no outer data. SharedInterp subtracts each unit support mean residual, averages centered residuals on sampled dates, interpolates shared series, adds own support mean and HGB prior. LIN raw linear interpolation.',
      endpoints='Primary paired location median common-query signed-log R2 and complete-window budget APE. Raw R2, MAE, absolute budget error, >50% APE risk, field-visit count and both macro/pooled summaries always reported. Known supports inserted only for complete-window budget.',
      novelty='Development feasibility pilot on already-inspected network. Multi-output GP is existing methodology. No claim of blind validation, active-learning algorithm, true annual budget, equal field cost, or global-first novelty.',
      data_sha256=sha(BASE/'data.parquet'),dense_sha256=sha(BASE/'dense_units.csv'),outer_prior_sha256=sha(BASE/'HistGradientBoosting/predictions.parquet'),source_sha256=sha(__file__))
    oldfile=OUT/'protocol.json'
    if oldfile.exists():
        assert json.loads(oldfile.read_text(encoding='utf-8'))==cfg,'Frozen protocol changed; use new directory.'
        frozen=json.loads((OUT/'input_hashes.json').read_text())
        assert all(sha(OUT/f)==v for f,v in frozen.items())
        print('Frozen inputs match; preserved.',flush=True);return
    data.to_parquet(OUT/'data.parquet',index=False);inventory.to_csv(OUT/'eligibility.csv',index=False)
    pd.DataFrame(manifest).to_parquet(OUT/'contexts.parquet',index=False)
    pd.DataFrame(cost).to_csv(OUT/'sampling_costs.csv',index=False)
    dump(oldfile,cfg);dump(OUT/'input_hashes.json',{f:sha(OUT/f) for f in ['data.parquet','eligibility.csv','contexts.parquet','sampling_costs.csv']})
    print(json.dumps({k:cfg[k] for k in ['groups','units','rows','locations']},ensure_ascii=False),flush=True)

def make_tasks(d,prior_column):
    tasks=[]
    for group,g in d.groupby('group',sort=True):
        g=g.sort_values(['u','j']);m=g.u.nunique();n=g.j.nunique()
        dates=g[g.u.eq(0)].Date
        t=(dates-dates.min()).dt.days.to_numpy(float)
        y=g[Y].to_numpy().reshape(m,n)
        tasks.append(dict(group=group,location=int(g.location_group.iloc[0]),m=m,n=n,N=m*n,
          units=g.drop_duplicates('u').unit.tolist(),row_id=g.row_id.to_numpy().reshape(m,n),
          time=t,w=weights(t),y=y,z=slog(y),prior=g[prior_column].to_numpy().reshape(m,n),
          t=torch.tensor(np.tile(t,m)),u=torch.tensor(np.repeat(np.arange(m),n)),
          tz=torch.tensor(slog(y).ravel()),tp=torch.tensor(g[prior_column].to_numpy())))
    return tasks

class UnitGP(torch.nn.Module):
    def __init__(self,joint):
        super().__init__();self.joint=joint
        self.raw=torch.nn.Parameter(torch.tensor([0.,logit((1-.1)/1.9),logit((.7-.03)/2.97),logit((.7-.03)/2.97),logit((.7-.03)/2.97),logit((30-1)/179),logit((30-1)/179),logit((.6-.05)/1.95)]))
    def physical(self):
        v=self.raw
        return dict(offset=2*torch.tanh(v[0]),slope=.1+1.9*torch.sigmoid(v[1]),
          shared=.03+2.97*torch.sigmoid(v[2]) if self.joint else v[2]*0,
          private=.03+2.97*torch.sigmoid(v[3]),intercept=.03+2.97*torch.sigmoid(v[4]),
          ell_shared=1+179*torch.sigmoid(v[5]),ell_private=1+179*torch.sigmoid(v[6]),noise=.05+1.95*torch.sigmoid(v[7]))
    def cov(self,task,a,b,p):
        dist=(task['t'][a,None]-task['t'][None,b]).abs();same=task['u'][a,None].eq(task['u'][None,b])
        rs=math.sqrt(3)*dist/p['ell_shared'];rp=math.sqrt(3)*dist/p['ell_private']
        return p['shared']**2*(1+rs)*torch.exp(-rs)+(p['private']**2*(1+rp)*torch.exp(-rp)+p['intercept']**2)*same
    def loss(self,task,s,q):
        p=self.physical();s=torch.tensor(s);q=torch.tensor(q)
        mu=p['offset']+p['slope']*task['tp']
        ks=self.cov(task,s,s,p)+(p['noise']**2+1e-6)*torch.eye(len(s))
        cross=self.cov(task,q,s,p);chol=torch.linalg.cholesky(ks)
        mean=mu[q]+cross@torch.cholesky_solve((task['tz'][s]-mu[s])[:,None],chol).squeeze(1)
        var=self.cov(task,q,q,p)-cross@torch.cholesky_solve(cross.T,chol)+(p['noise']**2+1e-6)*torch.eye(len(q))
        var=(var+var.T)/2;chq=torch.linalg.cholesky(var);r=task['tz'][q]-mean
        nll=(.5*(r@torch.cholesky_solve(r[:,None],chq).squeeze(1))+torch.log(torch.diag(chq)).sum()+.5*len(q)*math.log(2*math.pi))/len(q)
        return nll+.001*(p['offset']**2+(p['slope']-1)**2)

def train(tasks,joint,dest,outer):
    model=UnitGP(joint);opt=torch.optim.Adam(model.parameters(),lr=LR)
    rng=np.random.default_rng(SEED+outer);byloc={l:[i for i,t in enumerate(tasks) if t['location']==l] for l in sorted({t['location'] for t in tasks})}
    history=[];events=[]
    for step in range(STEPS):
        opt.zero_grad();losses=[]
        for b in range(BATCH):
            loc=int(rng.choice(list(byloc)));task=tasks[int(rng.choice(byloc[loc]))];rep=int(rng.integers(REPS));sch=SCHEDULES[int(rng.integers(len(SCHEDULES)))]
            c=contexts(task['m'],task['n'],task['group'],rep)[sch]
            s=(c+np.arange(task['m'])[:,None]*task['n']).ravel()
            q=np.setdiff1d(np.arange(task['N']),s);q=np.sort(rng.choice(q,min(QCAP,len(q)),replace=False))
            assert not np.intersect1d(s,q).size and task['location']!=outer
            losses.append(model.loss(task,s,q));events.append(dict(step=step,group=task['group'],location=loc,rep=rep,schedule=sch,query_indices=q.tolist()))
        loss=torch.stack(losses).mean();assert bool(torch.isfinite(loss));loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.);assert bool(torch.isfinite(norm));opt.step()
        history.append(dict(step=step+1,loss=float(loss.detach()),grad_norm=float(norm)))
    name='JointGP' if joint else 'IndependentGP'
    p={k:float(v.detach()) for k,v in model.physical().items()}
    dump(dest/f'{name}_parameters.json',p);dump(dest/f'{name}_episodes.json',events)
    pd.DataFrame(history).to_csv(dest/f'{name}_training.csv',index=False);torch.save(model.state_dict(),dest/f'{name}_state.pt')
    return p

def covariance(t1,u1,t2,u2,p,no_borrow=False):
    dist=np.abs(t1[:,None]-t2[None,:]);same=u1[:,None]==u2[None,:]
    rs=math.sqrt(3)*dist/p['ell_shared'];rp=math.sqrt(3)*dist/p['ell_private']
    cov=p['shared']**2*(1+rs)*np.exp(-rs)+(p['private']**2*(1+rp)*np.exp(-rp)+p['intercept']**2)*same
    return cov*same if no_borrow else cov

def predict(task,c,p,no_borrow=False):
    """Only y at the supplied c enters predictions. No task-level label summaries."""
    m,n=task['m'],task['n'];s=(c+np.arange(m)[:,None]*n).ravel()
    t=np.tile(task['time'],m);u=np.repeat(np.arange(m),n);mu=p['offset']+p['slope']*task['prior'].ravel()
    ks=covariance(t[s],u[s],t[s],u[s],p,no_borrow)+(p['noise']**2+1e-6)*np.eye(len(s))
    cross=covariance(t,u,t[s],u[s],p,no_borrow);chol=cho_factor(ks,lower=True)
    mean=mu+cross@cho_solve(chol,task['z'].ravel()[s]-mu[s])
    var=p['shared']**2+p['private']**2+p['intercept']**2+p['noise']**2+1e-6-np.einsum('ij,ji->i',cross,cho_solve(chol,cross.T))
    assert np.isfinite(mean).all() and np.all(var>0)
    return mean.reshape(m,n),var.reshape(m,n)

def simple_predictions(task,c):
    m,n=task['m'],task['n'];t=task['time'];lin=np.zeros((m,n));centered=[];times=[];offset=[]
    for u in range(m):
        s=c[u];lin[u]=np.interp(t,t[s],task['y'][u,s]);r=task['z'][u,s]-task['prior'][u,s];o=np.mean(r)
        offset.append(o);centered.extend(r-o);times.extend(t[s])
    pooled=pd.DataFrame(dict(t=times,r=centered)).groupby('t').r.mean()
    shared=np.interp(t,pooled.index.to_numpy(),pooled.to_numpy())
    return {'LIN':slog(lin),'SharedInterp':task['prior']+np.asarray(offset)[:,None]+shared[None,:]}

def evaluate(tasks,pars,v4,dest):
    rows=[];frames=[];audit=[]
    for task in tasks:
        m,n=task['m'],task['n'];t=task['time'];y=task['y'];z=task['z'];w=task['w']
        for rep in range(REPS):
            ctx=contexts(m,n,task['group'],rep)
            common=[np.setdiff1d(np.arange(n),np.unique(np.concatenate([ctx[s][u] for s in SCHEDULES]))) for u in range(m)]
            for sch,c in ctx.items():
                preds=simple_predictions(task,c);vars={}
                for name,p in [('V4_GP',v4),('IndependentGP',pars['IndependentGP']),('JointGP',pars['JointGP']),('JointNoBorrow',pars['JointGP'])]:
                    preds[name],vars[name]=predict(task,c,p,no_borrow=name=='JointNoBorrow')
                if rep==0:
                    copied=dict(task);perturb=z.copy()
                    for u in range(m): perturb[u,np.setdiff1d(np.arange(n),c[u])]+=100
                    copied['z']=perturb
                    a,_=predict(copied,c,pars['JointGP']);err=float(np.max(np.abs(a-preds['JointGP'])))
                    assert err==0
                    audit.append(dict(group=task['group'],schedule=sch,unmeasured_label_perturbation_max_prediction_change=err))
                for method,pred in preds.items():
                    raw=inverse(pred);assert np.isfinite(raw).all()
                    for u in range(m):
                        native=np.setdiff1d(np.arange(n),c[u]);q=common[u]
                        ref=float(w@y[u]);completed=raw[u].copy();completed[c[u]]=y[u,c[u]];budget=float(w@completed)
                        row=dict(group=task['group'],unit=task['units'][u],location=task['location'],rep=rep,schedule=sch,method=method,n_common=len(q),n_native=len(native),reference_budget=ref,pred_budget=budget,budget_AE=abs(budget-ref),budget_APE=100*abs(budget-ref)/abs(ref) if ref else np.nan,budget_bias=budget-ref,budget_NAE_absflux=abs(budget-ref)/float(w@np.abs(y[u])) if w@np.abs(y[u])>0 else np.nan)
                        for scope,ix in [('common',q),('native',native)]:
                            for scale,truth,pr in [('slog',z[u,ix],pred[u,ix]),('raw',y[u,ix],raw[u,ix])]:
                                row.update({f'{k}_{scale}_{scope}':v for k,v in score(truth,pr).items()})
                        rows.append(row)
                        frames.append(pd.DataFrame(dict(group=task['group'],unit=task['units'][u],location=task['location'],rep=rep,schedule=sch,method=method,row_id=task['row_id'][u,native],observed=y[u,native],pred_slog=pred[u,native],pred_raw=raw[u,native],variance_slog=vars[method][u,native] if method in vars else np.nan,is_common=np.isin(native,q))))
        print(f"evaluated {task['group']} ({m} units, {n} dates)",flush=True)
    pd.DataFrame(rows).to_parquet(dest/'runs.parquet',index=False)
    pd.concat(frames,ignore_index=True).to_parquet(dest/'query_predictions.parquet',index=False)
    dump(dest/'label_perturbation_audit.json',audit)

def run_outer(outer):
    dest=OUT/f'outer_{outer}';dest.mkdir(exist_ok=True)
    sig=sha(OUT/'protocol.json');done=dest/'completed.json'
    if done.exists():
        assert json.loads(done.read_text())['signature']==sig;return outer,'cached'
    start=time.time()
    try:
        d=pd.read_parquet(OUT/'data.parquet');old=OLD/f'outer_{outer}'
        prov=json.loads((old/'inner_prior_provenance.json').read_text())
        assert prov['outer']==outer and prov['disjoint_location_assertions_passed']
        for f in prov['fits']:
            assert outer not in f['train_locations']+f['validation_locations']
            assert not set(f['train_locations'])&set(f['validation_locations'])
        ip=pd.read_parquet(old/'inner_oof_predictions.parquet').set_index('row_id')
        tr=d[d.location_group.ne(outer)].copy();te=d[d.location_group.eq(outer)].copy()
        assert not set(ip.location_group)&{outer};assert set(tr.row_id)<=set(ip.index)
        tr['inner_prior']=ip.loc[tr.row_id,'inner_prior'].to_numpy()
        assert np.allclose(ip.loc[tr.row_id,Y],tr[Y])
        train_tasks=make_tasks(tr,'inner_prior');test_tasks=make_tasks(te,'outer_prior')
        dump(dest/'provenance.json',dict(outer=outer,train_locations=sorted(map(int,tr.location_group.unique())),test_groups=[t['group'] for t in test_tasks],inner_oof_sha256=sha(old/'inner_oof_predictions.parquet'),inner_provenance_sha256=sha(old/'inner_prior_provenance.json'),v4_parameter_sha256=sha(old/'stationary_nll_parameters.json'),all_training_labels_exclude_outer=True))
        pars={}
        for joint in [False,True]:
            name='JointGP' if joint else 'IndependentGP';pars[name]=train(train_tasks,joint,dest,outer)
            print(f'outer {outer} {name} trained ({time.time()-start:.1f}s)',flush=True)
        vp=json.loads((old/'stationary_nll_parameters.json').read_text())['parameters']
        v4=dict(offset=vp['offset'],slope=vp['slope'],shared=0.,private=vp['amplitude'],intercept=0.,ell_shared=vp['length'],ell_private=vp['length'],noise=vp['noise'])
        evaluate(test_tasks,pars,v4,dest)
        dump(done,dict(signature=sig,seconds=time.time()-start,outer=outer,methods=METHODS,outputs={f:sha(dest/f) for f in ['runs.parquet','query_predictions.parquet']}))
        return outer,'complete'
    except Exception:
        (dest/'error.txt').write_text(traceback.format_exc(),encoding='utf-8');print(traceback.format_exc(),flush=True);return outer,'FAILED'

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--run',action='store_true');ap.add_argument('--workers',type=int,default=2);ap.add_argument('--locations',type=int,nargs='+');a=ap.parse_args()
    if a.prepare:prepare()
    if a.run:
        assert sha(__file__)==json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))['source_sha256']
        locations=a.locations or json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))['locations']
        if a.workers==1:
            for l in locations:print(run_outer(l),flush=True)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
                for result in pool.map(run_outer,locations):print(result,flush=True)
