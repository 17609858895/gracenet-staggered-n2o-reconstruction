"""Audit and summarize the frozen cross-unit monitoring-design pilot."""
from pathlib import Path
import json,sys,hashlib,os
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
import numpy as np
import pandas as pd
from scipy.stats import norm
from benchmark_cross_unit_design import (OUT,BASE,OLD,SCHEDULES,METHODS,REPS,K,SEED,
    sha,dump,score,slog,make_tasks,contexts,predict,covariance)

def boot(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    draws=np.random.default_rng(SEED).choice(x,(20000,len(x)),replace=True)
    q=np.quantile(np.median(draws,axis=1),[.025,.975])
    return dict(paired_median=float(np.median(x)),ci_low=q[0],ci_high=q[1],improved=int((x>0).sum()),n=len(x))

def main():
    cfg=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    ds=pd.read_parquet(OUT/'data.parquet');manifest=pd.read_parquet(OUT/'contexts.parquet')
    for f,h in json.loads((OUT/'input_hashes.json').read_text()).items(): assert sha(OUT/f)==h
    assert sha(Path(__file__).with_name('benchmark_cross_unit_design.py'))==cfg['source_sha256']
    assert manifest.groupby(['unit','rep','schedule']).size().eq(K).all()
    costs=pd.read_csv(OUT/'sampling_costs.csv')
    assert costs.groupby(['group','rep']).labels.nunique().eq(1).all()
    assert costs[costs.schedule.eq('sync')].visits.eq(10).all()
    assert costs[costs.schedule.eq('stagger20')].visits.le(20).all()
    rf=[];pooled=[];audits=[];coverage=[]
    for loc in cfg['locations']:
        p=OUT/f'outer_{loc}';done=json.loads((p/'completed.json').read_text())
        assert done['signature']==sha(OUT/'protocol.json')
        for f,h in done['outputs'].items(): assert sha(p/f)==h
        prov=json.loads((p/'provenance.json').read_text())
        assert loc not in prov['train_locations']
        old=OLD/f'outer_{loc}'
        assert sha(old/'inner_oof_predictions.parquet')==prov['inner_oof_sha256']
        assert sha(old/'inner_prior_provenance.json')==prov['inner_provenance_sha256']
        assert sha(old/'stationary_nll_parameters.json')==prov['v4_parameter_sha256']
        for a in json.loads((p/'label_perturbation_audit.json').read_text()):
            assert a['unmeasured_label_perturbation_max_prediction_change']==0
        episodes=[]
        for method in ['IndependentGP','JointGP']:
            episodes.append(json.loads((p/f'{method}_episodes.json').read_text()))
            curve=pd.read_csv(p/f'{method}_training.csv');assert len(curve)==cfg['steps'] and np.isfinite(curve[['loss','grad_norm']]).all().all()
        assert episodes[0]==episodes[1]
        r=pd.read_parquet(p/'runs.parquet');q=pd.read_parquet(p/'query_predictions.parquet')
        assert set(r.method)==set(METHODS) and set(r.schedule)==set(SCHEDULES)
        assert not r.duplicated(['unit','rep','method','schedule']).any()
        assert r.groupby(['unit','rep']).n_common.nunique().eq(1).all()
        assert r.groupby(['unit','rep']).reference_budget.nunique().eq(1).all()
        assert r.groupby(['unit','rep']).size().eq(len(SCHEDULES)*len(METHODS)).all()
        assert np.isfinite(q[['observed','pred_slog','pred_raw']]).all().all()
        assert not q.duplicated(['unit','rep','schedule','method','row_id']).any()
        assert q.merge(manifest[['row_id','rep','schedule']],on=['row_id','rep','schedule'],how='inner').empty
        expected_common=q[q.is_common & q.method.eq('LIN') & q.schedule.eq('sync')][['unit','rep','row_id']].sort_values(['unit','rep','row_id']).reset_index(drop=True)
        for (sch,method),part in q.groupby(['schedule','method']):
            common=part[part.is_common]
            assert common[['unit','rep','row_id']].sort_values(['unit','rep','row_id']).reset_index(drop=True).equals(expected_common)
            for scope,sub in [('common',common),('native',part)]:
                for scale,y,pred in [('raw',sub.observed.to_numpy(),sub.pred_raw.to_numpy()),('slog',slog(sub.observed.to_numpy()),sub.pred_slog.to_numpy())]:
                    pooled.append(dict(location=loc,schedule=sch,method=method,scope=scope,scale=scale,n=len(y),sum_y=y.sum(),sum_y2=(y*y).sum(),sse=((y-pred)**2).sum(),sae=np.abs(y-pred).sum()))
            if method not in ['LIN','SharedInterp']:
                err=np.abs(slog(common.observed)-common.pred_slog);sd=np.sqrt(common.variance_slog)
                cv=common[['unit','location']].copy();cv['covered']=err<=norm.ppf(.95)*sd;cv['width_slog']=2*norm.ppf(.95)*sd
                cv=cv.groupby(['location','unit'])[['covered','width_slog']].mean().reset_index();cv['schedule']=sch;cv['method']=method;coverage.append(cv)
        # Recompute all per-unit daily metrics from saved query predictions.
        recomputed=[]
        for keys,part in q[q.is_common].groupby(['unit','rep','schedule','method'],sort=False):
            a=score(slog(part.observed.to_numpy()),part.pred_slog.to_numpy())['R2']
            b=score(part.observed.to_numpy(),part.pred_raw.to_numpy())['R2']
            recomputed.append(dict(zip(['unit','rep','schedule','method'],keys),a=a,b=b))
        check=r.merge(pd.DataFrame(recomputed),on=['unit','rep','schedule','method'],validate='one_to_one')
        assert np.allclose(check.a,check.R2_slog_common,equal_nan=True) and np.allclose(check.b,check.R2_raw_common,equal_nan=True)
        # Query-label perturbation, no-borrow independence, and unit permutation.
        task=make_tasks(ds[ds.location_group.eq(loc)],'outer_prior')[0]
        c=contexts(task['m'],task['n'],task['group'],0)['stagger']
        par=json.loads((p/'JointGP_parameters.json').read_text());ref,var=predict(task,c,par)
        pert=dict(task);pert['z']=task['z'].copy()
        # Add to every other unit; independent marginal must not respond in unit0.
        pert['z'][1:]+=5
        a,_=predict(task,c,par,True);b,_=predict(pert,c,par,True)
        assert np.allclose(a[0],b[0],atol=1e-12)
        perm=np.arange(task['m'])[::-1];per=dict(task)
        for field in ['z','y','prior','row_id']:per[field]=task[field][perm]
        a,_=predict(per,c[perm],par);perr=float(np.max(np.abs(a-ref[perm])))
        assert perr<1e-8
        # True frozen V4 predictions cross-checked against the original Torch implementation.
        import torch
        from benchmark_learned_event_gp import LearnedGP
        mdl=LearnedGP(event=False);mdl.load_state_dict(torch.load(old/'stationary_nll_state.pt',weights_only=True));mdl.eval()
        vp=json.loads((old/'stationary_nll_parameters.json').read_text())['parameters']
        mapped=dict(offset=vp['offset'],slope=vp['slope'],shared=0.,private=vp['amplitude'],intercept=0.,ell_shared=vp['length'],ell_private=vp['length'],noise=vp['noise'])
        allmean,_=predict(task,c,mapped)
        onetask=dict(n=task['n'],t=torch.tensor(task['time']),z=torch.tensor(task['z'][0]),prior=torch.tensor(task['prior'][0]))
        with torch.no_grad():mean,variance,qix,_=mdl.conditional(onetask,c[0],need_nll=False)
        v4err=float(np.max(np.abs(mean.numpy()-allmean[0,qix.numpy()])));assert v4err<1e-8
        rf.append(r);audits.append(dict(location=loc,query_rows=len(q),runs=len(r),common_rows=len(expected_common),matched_contexts=True,matched_common_queries=True,recomputed_metrics_passed=True,unit_permutation_error=perr,v4_match_error=v4err))
    R=pd.concat(rf,ignore_index=True);R.to_parquet(OUT/'all_runs.parquet',index=False)
    cols=[c for c in R if c.startswith(('R2_','RMSE_','MAE_','budget_'))]
    U=R.groupby(['schedule','method','location','unit'])[cols].median().reset_index()
    L=U.groupby(['schedule','method','location'])[cols].median().reset_index()
    U.to_csv(OUT/'unit_metrics.csv',index=False);L.to_csv(OUT/'location_metrics.csv',index=False)
    S=L.groupby(['schedule','method'])[cols].median().reset_index()
    risks=[]
    for (sch,met),g in R.groupby(['schedule','method']):
        f=g[np.isfinite(g.budget_APE)].copy();f['bad']=f.budget_APE>50
        macro=f.groupby(['location','unit']).bad.mean().groupby('location').mean()
        risks.append(dict(schedule=sch,method=met,risk_pooled_percent=100*f.bad.mean(),risk_macro_percent=100*macro.mean(),risk_numerator=int(f.bad.sum()),risk_denominator=len(f),budget_MAE_pooled=f.budget_AE.mean()))
    S=S.merge(pd.DataFrame(risks),on=['schedule','method']);S.to_csv(OUT/'summary.csv',index=False)
    pooled=pd.DataFrame(pooled);pooled.to_csv(OUT/'pooled_sufficient_statistics.csv',index=False)
    P=pooled.groupby(['schedule','method','scope','scale'])[['n','sum_y','sum_y2','sse','sae']].sum().reset_index()
    P['R2']=1-P.sse/(P.sum_y2-P.sum_y**2/P.n);P['RMSE']=np.sqrt(P.sse/P.n);P['MAE']=P.sae/P.n;P.to_csv(OUT/'pooled_metrics.csv',index=False)
    C=pd.concat(coverage,ignore_index=True);CL=C.groupby(['schedule','method','location'])[['covered','width_slog']].mean().reset_index()
    CL.to_csv(OUT/'coverage_by_location.csv',index=False)
    comparisons=[('stagger','JointGP','sync','V4_GP'),('stagger','JointGP','sync','IndependentGP'),('stagger','JointGP','sync','JointGP'),('stagger20','JointGP','sync','V4_GP'),('stagger20','JointGP','sync','IndependentGP'),('stagger20','JointGP','sync','JointGP')]
    comparisons += [(sch,'JointGP',sch,control) for sch in SCHEDULES for control in ['V4_GP','IndependentGP','JointNoBorrow','SharedInterp']]
    comparisons += [('stagger','IndependentGP','sync','IndependentGP'),('stagger20','IndependentGP','sync','IndependentGP')]
    paired=[]
    for sch,method,bs,bm in comparisons:
        a=L[L.schedule.eq(sch)&L.method.eq(method)].set_index('location')
        b=L[L.schedule.eq(bs)&L.method.eq(bm)].set_index('location');assert a.index.equals(b.index)
        for metric in ['R2_slog_common','R2_raw_common','MAE_raw_common','budget_APE','budget_AE','budget_NAE_absflux']:
            v=(a[metric]-b[metric])*(1 if metric.startswith('R2') else -1)
            paired.append(dict(schedule=sch,method=method,control_schedule=bs,control_method=bm,metric=metric,**boot(v)))
    PD=pd.DataFrame(paired);PD.to_csv(OUT/'paired_location_contrasts.csv',index=False)
    # Benefit interaction: effect of joint borrowing under stagger minus under sync.
    interaction=[]
    for sch in ['stagger20','stagger']:
        for metric in ['R2_slog_common','R2_raw_common','budget_APE']:
            pv=L.pivot(index='location',columns=['schedule','method'],values=metric)
            di=(pv[(sch,'JointGP')]-pv[(sch,'IndependentGP')])-(pv[('sync','JointGP')]-pv[('sync','IndependentGP')])
            di=di*(1 if metric.startswith('R2') else -1)
            interaction.append(dict(schedule=sch,metric=metric,**boot(di)))
    pd.DataFrame(interaction).to_csv(OUT/'factorial_interaction.csv',index=False)
    CV=costs.groupby(['schedule','group','location'])[['labels','visits']].median().reset_index()
    CV.to_csv(OUT/'cost_by_group.csv',index=False)
    dump(OUT/'integrity_audit.json',dict(passed=True,folds=audits,locations=len(audits),all_runs=len(R),unit_years=ds.unit.nunique(),common_scope='Identical unmeasured unit-day-repetition rows across every method and schedule',code_sha256={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('benchmark_cross_unit_design.py')]}))
    print(S[['schedule','method','R2_slog_common','R2_raw_common','budget_APE','risk_pooled_percent']].round(4).to_string(index=False))
    print(PD[(PD.method=='JointGP')&(PD.control_schedule=='sync')&(PD.metric.isin(['R2_slog_common','budget_APE']))].to_string(index=False))

if __name__=='__main__':main()
