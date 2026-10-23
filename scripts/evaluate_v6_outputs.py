"""v6 output-only validation. Frozen r2 folds/contexts/query; NEVER fit any GP.

python scripts/evaluate_v6_outputs.py --prepare
python scripts/evaluate_v6_outputs.py --run --workers 2
python scripts/summarize_v6_outputs.py
"""
from __future__ import annotations
import os
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
for _key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_key] = '2'
import argparse, concurrent.futures, datetime, hashlib, json, platform, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.special import ndtr
from scipy.linalg import cho_factor, cho_solve
from scipy.integrate import quad
from benchmark_cross_unit_design import ROOT, OUT as SOURCE, OLD, Y, slog, inverse, weights, covariance, sha, dump, score

OUT = ROOT/'results/v6_output_scope_20261017'
MODELS = ['JointGP','V4_GP','IndependentGP']
SCHEDULES = ['sync','stagger20','stagger']
OUTPUTS = ['point','gaussian_mean','duan']
THRESHOLDS = [1.,2.,5.]
BOOT_SEED, BOOT_N = 20261017, 20000

def gaussian_mean(mu, var):
    """Exact E[sign(Z)expm1(abs(Z))], Z~N(mu,var), predictive noise included."""
    mu, var = np.asarray(mu), np.asarray(var)
    assert np.all(var >= 0)
    sd=np.sqrt(np.maximum(var,1e-300))
    ans=(np.exp(mu+var/2)*ndtr((mu+var)/sd)
         -np.exp(-mu+var/2)*ndtr((-mu+var)/sd)-2*ndtr(mu/sd)+1)
    return np.where(var==0,inverse(mu),ans)

class Smear:
    """Exact empirical signed-log Duan integral, O(log n) per prediction.

    Ordinary unweighted pooled training residuals; no centering, trimming,
    variance scaling, clipping, tuning, or use of held-out-location labels.
    """
    def __init__(self, residual):
        self.e=np.sort(np.asarray(residual,float));self.n=len(self.e)
        assert self.n and np.isfinite(self.e).all()
        # Suffix positive exp and prefix negative exp avoid cancellation.
        self.pos=np.r_[np.cumsum(np.exp(self.e[::-1]))[::-1],0.]
        self.neg=np.r_[0.,np.cumsum(np.exp(-self.e))]
    def __call__(self, mu):
        mu=np.asarray(mu,float);k=np.searchsorted(self.e,-mu,side='left')
        return (np.exp(mu)*self.pos[k]-np.exp(-mu)*self.neg[k]+2*k-self.n)/self.n

def mathematical_checks():
    errors=[]
    for mu in [-3.,-0.1,0.,0.2,3.]:
        for var in [.02,.3,1.8]:
            sd=np.sqrt(var)
            f=lambda z: float(inverse(z))*np.exp(-.5*((z-mu)/sd)**2)/(sd*np.sqrt(2*np.pi))
            numeric=quad(f,mu-12*sd,0,epsabs=1e-9)[0]+quad(f,0,mu+12*sd,epsabs=1e-9)[0]
            analytic=float(gaussian_mean(mu,var));errors.append(abs(analytic-numeric))
            assert np.isclose(analytic,numeric,rtol=1e-8,atol=1e-8)
    e=np.array([-4.,-1.,0.,.3,1.8,3.]);m=np.linspace(-4,4,51)
    err=float(np.max(np.abs(Smear(e)(m)-inverse(m[:,None]+e).mean(axis=1))))
    assert err<1e-10 and np.allclose(gaussian_mean(m,np.zeros(len(m))),inverse(m))
    return dict(gaussian_quadrature_max_abs_error=max(errors),smearing_brute_force_max_abs_error=err)

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():
        verify_inputs();print('Preserved frozen v6 protocol and inputs.',flush=True);return
    cfg=json.loads((SOURCE/'protocol.json').read_text(encoding='utf-8'))
    inv=[]
    for p in (ROOT/'04_论文设计').rglob('*框架*'):
        if p.is_file():
            st=p.stat();inv.append(dict(path=str(p.relative_to(ROOT)),modified=datetime.datetime.fromtimestamp(st.st_mtime).isoformat(),mtime_ns=st.st_mtime_ns,bytes=st.st_size,sha256=sha(p)))
    inv=sorted(inv,key=lambda z:z['mtime_ns'],reverse=True)
    assert Path(inv[0]['path']).name=='论文框架_v5_日期预算与原尺度优化_实测版_20261017.md'
    pd.DataFrame(inv).to_csv(OUT/'framework_inventory_before.csv',index=False,encoding='utf-8-sig')
    (OUT/'README_before.txt').write_bytes((ROOT/'README_中文.md').read_bytes())
    paths=[SOURCE/f for f in ['data.parquet','contexts.parquet','protocol.json','sampling_costs.csv','input_hashes.json']]
    for loc in cfg['locations']:
        paths += [SOURCE/f'outer_{loc}'/f for f in ['query_predictions.parquet','runs.parquet','JointGP_parameters.json','IndependentGP_parameters.json','JointGP_state.pt','IndependentGP_state.pt','provenance.json','completed.json']]
        paths += [OLD/f'outer_{loc}'/f for f in ['stationary_nll_parameters.json','stationary_nll_state.pt','inner_oof_predictions.parquet','inner_prior_provenance.json']]
    dump(OUT/'input_hashes.json',{str(p.relative_to(ROOT)):sha(p) for p in paths})
    protocol=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source=str(SOURCE.relative_to(ROOT)),locations=cfg['locations'],repetitions=20,models=MODELS,schedules=SCHEDULES,outputs=OUTPUTS,
      primary='signed-log R2 of fixed point output. v6 declaration after earlier inspected development results, not retrospective preregistration or untouched external confirmation.',
      no_refit='No GP or HGB training. Test mu/variance loaded from frozen r2 predictions. Only training-location conditional inference for smearing; exact saved contexts, never regenerate schedules.',
      common_query='Saved is_common from r2; validate identical (unit,rep,row_id) under all 9 model/schedule combinations. Budget uses full real observation grid with selected support truth inserted.',
      gaussian='Exact signed-log inverse Gaussian expectation using SAVED posterior predictive variance (includes observation noise and original nugget). No extra variance fitted.',
      duan='For each outer fold, method and schedule: e=z_true-mu at common unmeasured training-location rows, all 20 saved repetitions; nested inner-OOF HGB priors; original frozen outer GP parameters. Ordinary record-pooled unweighted empirical E_e[h(mu+e)]. No residual deletion, centering, clipping, or test-location calibration. Fits already used training labels: these are conditional training residuals, not independently cross-fitted GP calibration residuals. Repeated rows are calibration weights, not independent observations.',
      applicability='For each unit-year, median(abs(observed flux)) across its SAME r2 common-date grid, before sampling. STRICT < threshold. All units always reported. Low subset reports ONLY raw MAE/RMSE; above subset additionally R2. Rule uses flux magnitude, never model residual or R2. Retrospective descriptive scope, not a deployable gate or analytical detection classification.',
      thresholds_gN_ha_d=THRESHOLDS,thresholds_role='Fixed sensitivity cutoffs, not asserted universal analytical detection limits.',
      aggregation='Unit: median over 20 repetitions, then location: median across units, then macro: median across 7 locations. Pooled node R2/MAE/RMSE use all common unit-day-repetition predictions. Pooled budget APE: median of unit-year-repetition APE; pooled signed budget bias: mean of unit-year-repetition differences (g N/ha). Risk: percent of unit-year-repetitions APE>50, pooled and median of per-location proportions. Not aggregate national emissions.',
      contrasts='Difference of paired LOCATION summaries, A-B, not difference of overall medians. Bootstrap resamples paired locations 20000 times, seed20261017, median difference percentile95%. Main all-unit analysis has exactly7locations; sensitivity uses available locations with n explicitly reported, no imputation for empty sites. Signed bias has no generic improvement direction; absolute signed bias difference reported separately.',
      bootstrap_seed=BOOT_SEED,bootstrap_draws=BOOT_N,no_deletion='All 444 unit-years and seven folds remain in all-unit analysis. No label/residual outlier filtering, no alternative CV, no classification metric.')
    dump(OUT/'protocol.json',protocol)
    dump(OUT/'environment.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,threads={k:os.environ[k] for k in ['MKL_THREADING_LAYER','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']},mathematical_checks=mathematical_checks()))
    print('FROZEN protocol; original frameworks and source models hashed.',flush=True)

def verify_inputs():
    for rel,h in json.loads((OUT/'input_hashes.json').read_text(encoding='utf-8')).items():
        assert sha(ROOT/rel)==h,rel

def parameters(loc,method):
    if method!='V4_GP':return json.loads((SOURCE/f'outer_{loc}'/f'{method}_parameters.json').read_text())
    p=json.loads((OLD/f'outer_{loc}'/'stationary_nll_parameters.json').read_text())['parameters']
    return dict(offset=p['offset'],slope=p['slope'],shared=0.,private=p['amplitude'],intercept=0.,ell_shared=p['length'],ell_private=p['length'],noise=p['noise'])

def manifest_arrays(ctx,m,n,ids):
    arrays={};common={}
    for rep in range(20):
        all_a=[]
        for sch in SCHEDULES:
            part=ctx[ctx.rep.eq(rep)&ctx.schedule.eq(sch)].sort_values(['u','j'])
            assert len(part)==m*10 and part.groupby('u').size().eq(10).all()
            a=part.j.to_numpy().reshape(m,10)
            assert np.array_equal(ids[np.arange(m)[:,None],a].ravel(),part.row_id.to_numpy())
            arrays[rep,sch]=a;all_a.append(a)
        mask=np.ones((m,n),bool)
        for a in all_a:mask[np.arange(m)[:,None],a]=False
        common[rep]=mask.ravel()
    return arrays,common

def calibration(loc,d,ctx,dest):
    cache=dest/'training_residuals.parquet'
    if cache.exists():return pd.read_parquet(cache)
    tr=d[d.location_group.ne(loc)].copy()
    prov=json.loads((OLD/f'outer_{loc}'/'inner_prior_provenance.json').read_text())
    assert prov['outer']==loc and prov['disjoint_location_assertions_passed']
    for f in prov['fits']:
        assert loc not in f['train_locations']+f['validation_locations']
        assert not set(f['train_locations'])&set(f['validation_locations'])
    ip=pd.read_parquet(OLD/f'outer_{loc}'/'inner_oof_predictions.parquet').set_index('row_id')
    assert loc not in set(ip.location_group) and set(tr.row_id)<=set(ip.index)
    assert np.allclose(ip.loc[tr.row_id,Y],tr[Y])
    tr['calibration_prior']=ip.loc[tr.row_id,'inner_prior'].to_numpy()
    records=[];check=[]
    for group,g in tr.groupby('group',sort=True):
        g=g.sort_values(['u','j']);m=g.u.nunique();n=g.j.nunique();assert len(g)==m*n
        ids=g.row_id.to_numpy().reshape(m,n);z=slog(g[Y].to_numpy())
        t=(g.Date-g.Date.min()).dt.days.to_numpy(float);u=g.u.to_numpy()
        arrays,common=manifest_arrays(ctx[ctx.group.eq(group)],m,n,ids)
        loc_train=int(g.location_group.iloc[0]);assert loc_train!=loc
        for method in MODELS:
            p=parameters(loc,method);mu=p['offset']+p['slope']*g.calibration_prior.to_numpy()
            full=covariance(t,u,t,u,p)
            for rep in range(20):
                q=np.flatnonzero(common[rep])
                for sch in SCHEDULES:
                    a=arrays[rep,sch];s=(a+np.arange(m)[:,None]*n).ravel()
                    assert not np.intersect1d(q,s).size
                    # Inference only. Frozen covariance and prior; no optimization.
                    ks=full[np.ix_(s,s)]+(p['noise']**2+1e-6)*np.eye(len(s))
                    alpha=cho_solve(cho_factor(ks,lower=True,check_finite=False),z[s]-mu[s],check_finite=False)
                    pred=mu[q]+full[np.ix_(q,s)]@alpha
                    e=z[q]-pred
                    records.append(pd.DataFrame(dict(location=loc_train,row_id=ids.ravel()[q],rep=rep,schedule=sch,method=method,residual_slog=e)))
            del full
        check.append(dict(group=group,location=loc_train,rows=m*n))
        print(f'outer {loc}: training-only frozen inference {group}',flush=True)
    residuals=pd.concat(records,ignore_index=True)
    assert loc not in set(residuals.location)
    for c in ['schedule','method']:residuals[c]=residuals[c].astype('category')
    residuals.to_parquet(cache,index=False)
    dump(dest/'calibration_provenance.json',dict(outer=loc,train_locations=sorted(map(int,residuals.location.unique())),groups=check,residual_rows=len(residuals),gp_refits=0,source_contexts_sha256=sha(SOURCE/'contexts.parquet'),nested_prior_sha256=sha(OLD/f'outer_{loc}'/'inner_oof_predictions.parquet'),residual_sha256=sha(cache)))
    return residuals

def run_outer(loc):
    dest=OUT/f'outer_{loc}';dest.mkdir(exist_ok=True)
    signature=sha(OUT/'protocol.json')
    if (dest/'completed.json').exists():
        old=json.loads((dest/'completed.json').read_text());assert old['signature']==signature
        return loc,'cached'
    start=time.time()
    try:
        d=pd.read_parquet(SOURCE/'data.parquet');ctx=pd.read_parquet(SOURCE/'contexts.parquet')
        resid=calibration(loc,d,ctx,dest);smears={};factors=[]
        for (method,sch),g in resid.groupby(['method','schedule'],observed=True):
            smear=Smear(g.residual_slog.to_numpy());smears[method,sch]=smear
            factors.append(dict(outer=loc,method=method,schedule=sch,residuals=len(g),training_locations=g.location.nunique(),mean_e=g.residual_slog.mean(),sd_e=g.residual_slog.std(),positive_tail_factor=np.exp(g.residual_slog).mean(),negative_tail_factor=np.exp(-g.residual_slog).mean(),min_e=g.residual_slog.min(),max_e=g.residual_slog.max()))
        pd.DataFrame(factors).to_csv(dest/'smearing_factors.csv',index=False)
        del resid
        q=pd.read_parquet(SOURCE/f'outer_{loc}'/'query_predictions.parquet')
        q=q[q.method.isin(MODELS)].copy();q['gaussian_mean']=gaussian_mean(q.pred_slog.to_numpy(),q.variance_slog.to_numpy());q['duan']=np.nan
        for (method,sch),ind in q.groupby(['method','schedule']).groups.items():
            q.loc[ind,'duan']=smears[method,sch](q.loc[ind,'pred_slog'].to_numpy())
        assert np.isfinite(q[['pred_raw','gaussian_mean','duan']]).all().all()
        expected=None
        for _,g in q.groupby(['method','schedule']):
            a=g.loc[g.is_common,['unit','rep','row_id']].sort_values(['unit','rep','row_id']).reset_index(drop=True)
            if expected is None:expected=a
            else:assert a.equals(expected)
        te=d[d.location_group.eq(loc)].copy();te['weight']=0.
        for unit,ind in te.groupby('unit').groups.items():
            gg=te.loc[ind].sort_values('Date');tt=(gg.Date-gg.Date.min()).dt.days.to_numpy(float);te.loc[gg.index,'weight']=weights(tt)
        truth=te.set_index('row_id')
        assert np.allclose(q.observed,truth.loc[q.row_id,Y])
        q['weight']=truth.loc[q.row_id,'weight'].to_numpy()
        assert q.merge(ctx[['row_id','rep','schedule']],on=['row_id','rep','schedule'],how='inner').empty
        original=pd.read_parquet(SOURCE/f'outer_{loc}'/'runs.parquet')
        original=original[original.method.isin(MODELS)].copy()
        keys=['unit','rep','schedule','method'];reference=original.set_index(keys)
        runs=[];stats=[];maxerr={k:0. for k in ['R2_raw','MAE_raw','R2_slog','budget_APE','budget_bias']}
        for kk,g in q.groupby(keys,sort=False):
            ref=reference.loc[kk];common=g[g.is_common]
            yy=common.observed.to_numpy();zz=slog(yy)
            assert len(common)==ref.n_common
            for output,col in [('point','pred_raw'),('gaussian_mean','gaussian_mean'),('duan','duan')]:
                yp=common[col].to_numpy();zp=slog(yp)
                # Exact complete-grid error: support prediction error is zero.
                bias=float(np.dot(g.weight.to_numpy(),g[col].to_numpy()-g.observed.to_numpy()))
                budget=float(ref.reference_budget)+bias;ape=100*abs(bias)/abs(ref.reference_budget) if ref.reference_budget else np.nan
                row=dict(zip(keys,kk),location=loc,group=g.group.iloc[0],output=output,n_common=len(common),reference_budget=float(ref.reference_budget),pred_budget=budget,budget_APE=ape,budget_bias=bias,budget_AE=abs(bias),budget_signed_percent=100*bias/abs(ref.reference_budget) if ref.reference_budget else np.nan,budget_gt50=bool(ape>50) if np.isfinite(ape) else np.nan)
                for scale,y,pred in [('raw',yy,yp),('slog',zz,zp)]:
                    vals=score(y,pred);row.update({f'{k}_{scale}':v for k,v in vals.items()})
                    row.update({f'{k}_{scale}':float(v) for k,v in dict(sum_y=y.sum(),sum_y2=(y*y).sum(),sse=((y-pred)**2).sum(),sae=np.abs(y-pred).sum()).items()})
                if output=='point':
                    for k in maxerr:
                        oldkey=k+'_common' if k in ['R2_raw','MAE_raw','R2_slog'] else k
                        delta=abs(row[k]-float(ref[oldkey]));maxerr[k]=max(maxerr[k],delta)
                        assert np.isclose(row[k],ref[oldkey],rtol=2e-9,atol=2e-8,equal_nan=True),(kk,k,row[k],ref[oldkey])
                runs.append(row)
        R=pd.DataFrame(runs);assert len(R)==len(original)*3
        R.to_parquet(dest/'runs.parquet',index=False)
        q.to_parquet(dest/'query_outputs.parquet',index=False)
        dump(dest/'audit.json',dict(outer=loc,passed=True,point_max_abs_difference=maxerr,common_rows=len(expected),same_support_manifest=True,same_common_query=True,training_locations=sorted(int(x) for x in d.location_group.unique() if x!=loc),outer_absent_from_calibration=True,gp_refits=0,model_parameters_unchanged=True))
        dump(dest/'completed.json',dict(signature=signature,seconds=time.time()-start,outputs={f:sha(dest/f) for f in ['runs.parquet','query_outputs.parquet','training_residuals.parquet','smearing_factors.csv','audit.json']}))
        return loc,'complete'
    except Exception:
        (dest/'FAILED.txt').write_text(traceback.format_exc(),encoding='utf-8');raise

def main():
    a=argparse.ArgumentParser();a.add_argument('--prepare',action='store_true');a.add_argument('--run',action='store_true');a.add_argument('--workers',type=int,default=2);args=a.parse_args()
    if args.prepare:prepare()
    if args.run:
        verify_inputs();locs=json.loads((OUT/'protocol.json').read_text())['locations']
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            jobs={ex.submit(run_outer,int(l)):l for l in locs}
            for f in concurrent.futures.as_completed(jobs):print(f.result(),flush=True)
        verify_inputs()
        print('All folds complete; input/model hashes unchanged; zero model refits.',flush=True)

if __name__=='__main__':main()
