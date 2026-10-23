"""Paired seven-location summaries and fixed low-flux scope sensitivity for v6."""
from evaluate_v6_outputs import *

KEY=['schedule','method','output']
METRICS=['R2_slog','R2_raw','MAE_raw','RMSE_raw','budget_APE','budget_bias','budget_AE','budget_signed_percent']

def boot_difference(a,b,metric):
    common=a.index.intersection(b.index)
    x=(a.loc[common,metric]-b.loc[common,metric]).dropna().to_numpy(float)
    if not len(x):return dict(n_locations=0,paired_difference=np.nan,ci_low=np.nan,ci_high=np.nan,improved_locations=0)
    samples=np.random.default_rng(BOOT_SEED).choice(x,(BOOT_N,len(x)),replace=True)
    lo,hi=np.quantile(np.median(samples,axis=1),[.025,.975])
    higher=metric.startswith('R2')
    improved=int(np.sum(x>0 if higher else x<0)) if metric not in ['budget_bias','budget_signed_percent'] else np.nan
    return dict(n_locations=len(x),paired_difference=float(np.median(x)),ci_low=float(lo),ci_high=float(hi),improved_locations=improved)

def aggregate(r,scope):
    u=r.groupby(KEY+['location','unit'],observed=True)[METRICS].median().reset_index()
    l=u.groupby(KEY+['location'],observed=True)[METRICS].median().reset_index()
    risk=r.groupby(KEY+['location'],observed=True).agg(risk_percent=('budget_gt50',lambda x:100*x.mean()),n_unit_reps=('unit','size'),n_units=('unit','nunique'),n_budget_valid=('budget_APE','count')).reset_index()
    l=l.merge(risk,on=KEY+['location'],validate='one_to_one');l['abs_location_budget_bias']=l.budget_bias.abs()
    rows=[]
    for keys,g in r.groupby(KEY,observed=True):
        a=l[(l.schedule==keys[0])&(l.method==keys[1])&(l.output==keys[2])]
        row=dict(zip(KEY,keys),scope=scope,n_locations=len(a),n_units=g.unit.nunique(),n_unit_reps=len(g),n_common=int(g.n_common.sum()))
        for c in METRICS+['risk_percent']:row[c+'_location_median']=float(a[c].median())
        n=g.n_common.sum()
        for scale in ['raw','slog']:
            sy=g['sum_y_'+scale].sum();sy2=g['sum_y2_'+scale].sum();sse=g['sse_'+scale].sum();sae=g['sae_'+scale].sum()
            row['R2_'+scale+'_pooled']=float(1-sse/(sy2-sy**2/n)) if sy2>sy**2/n else np.nan
            row['MAE_'+scale+'_pooled']=float(sae/n);row['RMSE_'+scale+'_pooled']=float(np.sqrt(sse/n))
        row.update(budget_APE_pooled_median=float(g.budget_APE.median()),budget_bias_pooled_mean=float(g.budget_bias.mean()),budget_signed_percent_pooled_median=float(g.budget_signed_percent.median()),risk_percent_pooled=float(100*g.budget_gt50.mean()),risk_numerator=int(g.budget_gt50.sum()),risk_denominator=int(g.budget_gt50.notna().sum()),budget_AE_pooled_mean=float(g.budget_AE.mean()))
        rows.append(row)
    l['scope']=scope;u['scope']=scope
    return pd.DataFrame(rows),l,u

def comparisons():
    pairs=[]
    for s in SCHEDULES:
        for m in MODELS:
            for o in ['gaussian_mean','duan']:pairs.append(('output_change',(s,m,o),(s,m,'point')))
    for o in OUTPUTS:
        for s in ['stagger20','stagger']:
            for bm in ['V4_GP','IndependentGP','JointGP']:
                pairs.append(('monitoring_design',(s,'JointGP',o),('sync',bm,o)))
        pairs.append(('date_tradeoff',('stagger','JointGP',o),('stagger20','JointGP',o)))
        for s in SCHEDULES:
            for bm in ['IndependentGP','V4_GP']:pairs.append(('joint_borrowing',(s,'JointGP',o),(s,bm,o)))
    return pairs

def main():
    verify_inputs();cfg=json.loads((OUT/'protocol.json').read_text())
    R=[];audits=[]
    for loc in cfg['locations']:
        dest=OUT/f'outer_{loc}';done=json.loads((dest/'completed.json').read_text())
        assert done['signature']==sha(OUT/'protocol.json')
        for f,h in done['outputs'].items():assert sha(dest/f)==h
        R.append(pd.read_parquet(dest/'runs.parquet'));audits.append(json.loads((dest/'audit.json').read_text()))
    R=pd.concat(R,ignore_index=True)
    assert len(R)==444*20*27 and R.groupby(KEY).size().eq(8880).all()
    R.to_parquet(OUT/'all_runs.parquet',index=False)
    d=pd.read_parquet(SOURCE/'data.parquet')
    inv=d.groupby(['location_group','group','unit','SiteID','Exp Unit ID','Treatment ID','year'],dropna=False).agg(n_observed=(Y,'size'),median_flux=(Y,'median'),median_abs_flux=(Y,lambda x:np.median(np.abs(x))),min_flux=(Y,'min'),max_flux=(Y,'max'),first_date=('Date','min'),last_date=('Date','max')).reset_index().rename(columns={'location_group':'location'})
    for t in THRESHOLDS:inv[f'low_below_{t:g}']=inv.median_abs_flux<t
    assert len(inv)==444
    inv.to_csv(OUT/'SI_unit_year_flux_scope.csv',index=False,encoding='utf-8-sig')
    inv[inv.low_below_5].to_csv(OUT/'SI_low_flux_unit_years.csv',index=False,encoding='utf-8-sig')
    summaries=[];locs=[];units=[];low=[];low_locs=[];counts=[]
    scopes=[('all',R)]
    for t in THRESHOLDS:
        low_units=set(inv.loc[inv.median_abs_flux<t,'unit'])
        scopes.append((f'above_{t:g}',R[~R.unit.isin(low_units)]))
        rr=R[R.unit.isin(low_units)]
        uu=rr.groupby(KEY+['location','unit'])[['MAE_raw','RMSE_raw']].median().reset_index()
        ll=uu.groupby(KEY+['location'])[['MAE_raw','RMSE_raw']].median().reset_index();ll['threshold']=t;low_locs.append(ll)
        for keys,g in rr.groupby(KEY):
            a=ll[(ll.schedule==keys[0])&(ll.method==keys[1])&(ll.output==keys[2])];n=g.n_common.sum()
            low.append(dict(zip(KEY,keys),threshold=t,scope='low',n_units=g.unit.nunique(),n_locations=g.location.nunique(),n_common=int(n),MAE_raw_location_median=a.MAE_raw.median(),RMSE_raw_location_median=a.RMSE_raw.median(),MAE_raw_pooled=g.sae_raw.sum()/n,RMSE_raw_pooled=np.sqrt(g.sse_raw.sum()/n)))
        for loc in cfg['locations']:
            a=inv[inv.location.eq(loc)];counts.append(dict(threshold=t,location=loc,all_units=len(a),low_units=int((a.median_abs_flux<t).sum()),above_units=int((a.median_abs_flux>=t).sum())))
    for scope,r in scopes:
        s,l,u=aggregate(r,scope);summaries.append(s);locs.append(l);units.append(u)
    S=pd.concat(summaries,ignore_index=True);L=pd.concat(locs,ignore_index=True)
    S.to_csv(OUT/'summary_all_and_above.csv',index=False);S[S.scope.eq('all')].to_csv(OUT/'output_comparison_27.csv',index=False)
    L.to_csv(OUT/'location_metrics.csv',index=False)
    # Low-flow-only reports deliberately contain NO R2 or budget fields.
    pd.DataFrame(low).to_csv(OUT/'low_flux_MAE_RMSE_only.csv',index=False)
    low_locations=pd.concat(low_locs,ignore_index=True)
    low_locations.to_csv(OUT/'low_flux_by_location_MAE_RMSE_only.csv',index=False)
    low_pairs=[]
    for threshold,ls in low_locations.groupby('threshold'):
        for kind,a,b in comparisons():
            aa=ls[ls.schedule.eq(a[0])&ls.method.eq(a[1])&ls.output.eq(a[2])].set_index('location')
            bb=ls[ls.schedule.eq(b[0])&ls.method.eq(b[1])&ls.output.eq(b[2])].set_index('location')
            for metric in ['MAE_raw','RMSE_raw']:
                low_pairs.append(dict(threshold=threshold,comparison=kind,A_schedule=a[0],A_method=a[1],A_output=a[2],B_schedule=b[0],B_method=b[1],B_output=b[2],metric=metric,**boot_difference(aa,bb,metric)))
    pd.DataFrame(low_pairs).to_csv(OUT/'low_flux_paired_MAE_RMSE_only.csv',index=False)
    pd.DataFrame(counts).to_csv(OUT/'scope_counts_by_location.csv',index=False)
    pairs=[];differences=[]
    for scope,ls in L.groupby('scope'):
        for kind,a,b in comparisons():
            aa=ls[ls.schedule.eq(a[0])&ls.method.eq(a[1])&ls.output.eq(a[2])].set_index('location')
            bb=ls[ls.schedule.eq(b[0])&ls.method.eq(b[1])&ls.output.eq(b[2])].set_index('location')
            for metric in METRICS+['risk_percent','abs_location_budget_bias']:
                fields=dict(scope=scope,comparison=kind,A_schedule=a[0],A_method=a[1],A_output=a[2],B_schedule=b[0],B_method=b[1],B_output=b[2],metric=metric)
                pairs.append(dict(**fields,**boot_difference(aa,bb,metric)))
                for loc in cfg['locations']:
                    av=aa.loc[loc,metric] if loc in aa.index else np.nan;bv=bb.loc[loc,metric] if loc in bb.index else np.nan
                    differences.append(dict(**fields,location=loc,A=av,B=bv,difference=av-bv))
    pd.DataFrame(pairs).to_csv(OUT/'paired_location_contrasts.csv',index=False)
    pd.DataFrame(differences).to_csv(OUT/'paired_location_differences.csv',index=False)
    allp=S[S.scope.eq('all')&S.output.eq('point')]
    old=pd.read_csv(SOURCE/'summary.csv')
    joined=allp.merge(old,on=['schedule','method']);parity={}
    for newcol,oldcol in [('R2_slog_location_median','R2_slog_common'),('R2_raw_location_median','R2_raw_common'),('MAE_raw_location_median','MAE_raw_common'),('budget_APE_location_median','budget_APE'),('risk_percent_pooled','risk_pooled_percent')]:
        err=float(np.max(np.abs(joined[newcol]-joined[oldcol])));parity[newcol]=err;assert err<1e-7
    inv0=pd.read_csv(OUT/'framework_inventory_before.csv')
    assert all(sha(ROOT/r.path)==r.sha256 for r in inv0.itertuples())
    assert not any('R2' in c for c in pd.DataFrame(low).columns)
    dump(OUT/'integrity_audit.json',dict(passed=True,gp_refits=0,folds=audits,old_frameworks_unchanged=True,all_rows=len(R),unit_years=444,locations=7,repetitions=20,models=3,schedules=3,output_rules=3,point_summary_parity_max_abs_errors=parity,thresholds_fixed=THRESHOLDS,low_reports_have_no_R2=True,source_hashes_unchanged=True,main_bootstrap_clusters=7,scope_bootstrap='Available locations explicitly reported; empty locations shown as NA in per-location differences.',mathematical_checks=mathematical_checks()))
    print(S[S.scope.eq('all')][KEY+['R2_slog_location_median','R2_raw_location_median','R2_raw_pooled','MAE_raw_location_median','budget_APE_location_median','risk_percent_pooled']].round(5).to_string(index=False))
    print(pd.DataFrame(counts).groupby('threshold')[['all_units','low_units','above_units']].sum().to_string())

if __name__=='__main__':main()
