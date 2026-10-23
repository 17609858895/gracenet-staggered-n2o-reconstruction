"""Stratify frozen common-query errors and recover observed-window hot mass.

No model fitting/inference. All predictions are read from saved outer folds.
"""
from pathlib import Path
import json,hashlib,sys
import numpy as np
import pandas as pd
from prepare_v8_mechanism import ROOT,OUT,R2,ARMS,LOCATIONS,dump,sha,slog,bootstrap_median
DEST=OUT/'event_performance'
FEATURES=['N_bin','P3_bin','P7_bin','flux_bin']

def errors(common):
    parts=[];pooled=[]
    c=common.copy();c['All']='All'
    for feature in ['All']+FEATURES:
        keys=['arm','location','unit','rep',feature]
        a=c.groupby(keys,observed=True).agg(MAE_slog=('error_slog','mean'),MAE_raw=('error_raw','mean'),n_query=('row_id','size')).reset_index().rename(columns={feature:'stratum'})
        a['feature']=feature;parts.append(a)
        p=c.groupby(['arm',feature],observed=True).agg(MAE_slog=('error_slog','mean'),MAE_raw=('error_raw','mean'),n_query_repetitions=('row_id','size'),n_locations=('location','nunique'),n_units=('unit','nunique')).reset_index().rename(columns={feature:'stratum'})
        p['feature']=feature;pooled.append(p)
    unitrep=pd.concat(parts,ignore_index=True);unitrep.to_parquet(DEST/'stratified_unit_rep_errors.parquet',index=False)
    unit=unitrep.groupby(['arm','location','unit','feature','stratum'])[['MAE_slog','MAE_raw']].median().reset_index()
    loc=unit.groupby(['arm','location','feature','stratum'])[['MAE_slog','MAE_raw']].median().reset_index()
    counts=unitrep.groupby(['arm','location','feature','stratum']).agg(n_units=('unit','nunique'),n_unit_reps=('unit','size'),n_query_repetitions=('n_query','sum')).reset_index()
    loc=loc.merge(counts,on=['arm','location','feature','stratum'],validate='one_to_one')
    unit.to_csv(DEST/'stratified_unit_errors.csv',index=False);loc.to_csv(DEST/'stratified_location_errors.csv',index=False)
    pd.concat(pooled,ignore_index=True).to_csv(DEST/'stratified_pooled_errors.csv',index=False)
    return loc

def paired(loc,metrics,filename):
    records=[];summary=[]
    for (feature,stratum),part in loc.groupby(['feature','stratum']):
        for comparator,baseline in [('stagger20_Joint','sync_V4'),('stagger_Joint','sync_V4'),('stagger_Joint','stagger20_Joint')]:
            a=part[part.arm.eq(comparator)].set_index('location');b=part[part.arm.eq(baseline)].set_index('location')
            for metric in metrics:
                # Error reductions positive; peak fractions and recovery ratios use comparator-baseline.
                orientation='comparator_minus_baseline' if metric in ['peak_capture','hot_recovery_ratio','hot_common_recovery_ratio','hot_support_fraction'] else 'baseline_minus_comparator'
                delta=a[metric]-b[metric] if orientation.startswith('comparator') else b[metric]-a[metric]
                delta=delta.reindex(LOCATIONS)
                point,lo,hi,n=bootstrap_median(delta.to_numpy())
                summary.append(dict(feature=feature,stratum=stratum,metric=metric,comparator=comparator,baseline=baseline,orientation=orientation,paired_median=point,ci_low=lo,ci_high=hi,n_locations=n,improved_locations=int((delta>0).sum())))
                for location,value in delta.items():records.append(dict(feature=feature,stratum=stratum,metric=metric,comparator=comparator,baseline=baseline,location=location,difference=value))
    pd.DataFrame(records).to_csv(DEST/(filename+'_location_differences.csv'),index=False)
    s=pd.DataFrame(summary);s.to_csv(DEST/(filename+'_paired_bootstrap.csv'),index=False)
    return pd.DataFrame(records),s

def concentration(differences):
    rows=[]
    tests=[('N_bin','0–14 d','>42 d'),('N_bin','15–42 d','>42 d'),('P3_bin','Q4','Q1'),('P7_bin','Q4','Q1'),('flux_bin','>P90','≤P50')]
    for feature,high,low in tests:
        for comparator in ['stagger20_Joint','stagger_Joint']:
            for metric in ['MAE_slog','MAE_raw']:
                p=differences[(differences.feature.eq(feature))&differences.comparator.eq(comparator)&differences.baseline.eq('sync_V4')&differences.metric.eq(metric)]
                p=p.pivot(index='location',columns='stratum',values='difference').reindex(LOCATIONS)
                delta=p.get(high,pd.Series(np.nan,index=p.index))-p.get(low,pd.Series(np.nan,index=p.index))
                med,lo,hi,n=bootstrap_median(delta.to_numpy())
                rows.append(dict(feature=feature,high_stratum=high,low_stratum=low,comparator=comparator,metric=metric,paired_extra_MAE_reduction=med,ci_low=lo,ci_high=hi,n_locations=n))
    pd.DataFrame(rows).to_csv(DEST/'event_gain_concentration_bootstrap.csv',index=False)

def peaks(common):
    c=common[common.hot & common.observed.gt(0)].copy()
    c['captured']=c.pred_raw.between(.5*c.observed,2*c.observed)
    a=c.groupby(['arm','location','unit','rep']).agg(peak_capture=('captured','mean'),n_hot_queries=('row_id','size')).reset_index()
    a.to_parquet(DEST/'peak_capture_unit_rep.parquet',index=False)
    u=a.groupby(['arm','location','unit']).peak_capture.median().reset_index()
    loc=u.groupby(['arm','location']).peak_capture.median().reset_index();loc['feature']='hot';loc['stratum']='>P90 positive'
    loc.to_csv(DEST/'peak_capture_by_location.csv',index=False)
    c.groupby('arm').agg(peak_capture=('captured','mean'),hot_query_repetitions=('row_id','size'),n_units=('unit','nunique'),n_locations=('location','nunique')).to_csv(DEST/'peak_capture_pooled.csv')
    paired(loc,['peak_capture'],'peak_capture')
    return loc

def budgets(native,annotations):
    ctx=pd.read_parquet(R2/'contexts.parquet')
    supports=[]
    for arm,(schedule,method) in ARMS.items():
        s=ctx[ctx.schedule.eq(schedule)][['group','unit','location','rep','row_id']].copy();s['arm']=arm
        s['pred_raw']=s.row_id.map(annotations.set_index('row_id')['N2O gN/ha/d'])
        s['is_support']=True;s['is_common']=False;supports.append(s)
    n=native[['group','unit','location','rep','row_id','arm','pred_raw','is_common']].copy();n['is_support']=False
    whole=pd.concat([n]+supports,ignore_index=True)
    assert not whole.duplicated(['arm','rep','row_id']).any()
    a=annotations[['row_id','N2O gN/ha/d','hot','trapezoid_weight_days']].rename(columns={'N2O gN/ha/d':'observed'})
    whole=whole.merge(a,on='row_id',how='left',validate='many_to_one')
    assert len(whole)==len(annotations)*20*3
    w=whole.trapezoid_weight_days;y=whole.observed;hot=whole.hot
    for name,value in dict(reference=w*y,predicted=w*whole.pred_raw,positive_reference=w*np.maximum(y,0),
              hot_reference=w*y*hot,hot_predicted=w*whole.pred_raw*hot,
              hot_common_reference=w*y*hot*whole.is_common,hot_common_predicted=w*whole.pred_raw*hot*whole.is_common,
              hot_support_reference=w*y*hot*whole.is_support).items():whole[name]=value
    vals=['reference','predicted','positive_reference','hot_reference','hot_predicted','hot_common_reference','hot_common_predicted','hot_support_reference']
    b=whole.groupby(['arm','location','unit','rep'])[vals].sum().reset_index()
    b['hot_share_signed']=np.where(b.reference>0,b.hot_reference/b.reference,np.nan)
    b['hot_share_positiveflux']=np.where(b.positive_reference>0,b.hot_reference/b.positive_reference,np.nan)
    b['hot_recovery_ratio']=np.where(b.hot_reference>0,b.hot_predicted/b.hot_reference,np.nan)
    b['hot_common_recovery_ratio']=np.where(b.hot_common_reference>0,b.hot_common_predicted/b.hot_common_reference,np.nan)
    b['hot_absolute_recovery_error_percent']=100*np.abs(b.hot_recovery_ratio-1)
    b['hot_support_fraction']=np.where(b.hot_reference>0,b.hot_support_reference/b.hot_reference,np.nan)
    b.to_parquet(DEST/'hot_window_unit_rep.parquet',index=False)
    metrics=['hot_share_signed','hot_share_positiveflux','hot_recovery_ratio','hot_common_recovery_ratio','hot_absolute_recovery_error_percent','hot_support_fraction']
    u=b.groupby(['arm','location','unit'])[metrics].median().reset_index();u.to_csv(DEST/'hot_window_unit_summary.csv',index=False)
    loc=u.groupby(['arm','location'])[metrics].median().reset_index();loc['feature']='window';loc['stratum']='>P90'
    loc.to_csv(DEST/'hot_window_by_location.csv',index=False)
    pooled=b.groupby('arm')[vals].sum()
    pooled['hot_share_signed']=pooled.hot_reference/pooled.reference
    pooled['hot_share_positiveflux']=pooled.hot_reference/pooled.positive_reference
    pooled['hot_recovery_ratio']=pooled.hot_predicted/pooled.hot_reference
    pooled['hot_common_recovery_ratio']=pooled.hot_common_predicted/pooled.hot_common_reference
    pooled.to_csv(DEST/'hot_window_pooled_mass_ratios.csv')
    paired(loc,['hot_recovery_ratio','hot_common_recovery_ratio','hot_absolute_recovery_error_percent','hot_support_fraction'],'hot_window')
    # Recover original saved complete-window budget values, not only new analyses.
    old=pd.read_parquet(R2/'all_runs.parquet')
    key=['unit','rep','schedule','method']
    check=b.copy();check['schedule']=check.arm.map({k:v[0] for k,v in ARMS.items()});check['method']=check.arm.map({k:v[1] for k,v in ARMS.items()})
    checks=dict(whole_rows=len(whole),expected_whole_rows=len(annotations)*20*3,unique_node_arm_rep=True,
                n_unit_reps=len(b),negative_or_zero_reference=int((b.reference<=0).sum()),undefined_hot_mass=int((b.hot_reference<=0).sum()),unclipped_hot_share_gt_one=int((b.hot_share_signed>1).sum()),
                prior_unit_metric_columns=old.columns.tolist())
    j=check.merge(old[key+['reference_budget','pred_budget']],on=key,validate='one_to_one')
    assert len(j)==26640
    for current,saved in [('reference','reference_budget'),('predicted','pred_budget')]:
        err=float(np.max(np.abs(j[current]-j[saved])))
        assert np.allclose(j[current],j[saved],rtol=1e-10,atol=1e-8),(current,err)
        checks[current+'_max_saved_difference']=err
    checks['all_runs_sha256']=sha(R2/'all_runs.parquet')
    dump(DEST/'budget_integrity_checks.json',checks)
    return loc

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    assert (OUT/'analysis_protocol.json').exists()
    annotation=pd.read_parquet(OUT/'node_annotations.parquet')
    frames=[]
    for location in LOCATIONS:
        p=R2/f'outer_{location}'/'query_predictions.parquet'
        q=pd.read_parquet(p,columns=['group','unit','location','rep','schedule','method','row_id','observed','pred_slog','pred_raw','is_common'])
        for arm,(schedule,method) in ARMS.items():
            one=q[q.schedule.eq(schedule)&q.method.eq(method)].copy();one['arm']=arm;frames.append(one)
        print('Read frozen predictions, location',location,flush=True)
    native=pd.concat(frames,ignore_index=True);assert not native.duplicated(['arm','rep','row_id']).any()
    native.to_parquet(DEST/'native_predictions_selected_arms.parquet',index=False)
    common=native[native.is_common].copy()
    for arm in ARMS:assert len(common[common.arm.eq(arm)])==289760
    base=common[common.arm.eq('sync_V4')].sort_values(['rep','row_id'])
    for arm in ARMS:
        p=common[common.arm.eq(arm)].sort_values(['rep','row_id'])
        assert np.array_equal(p[['rep','row_id']].to_numpy(),base[['rep','row_id']].to_numpy())
        assert np.array_equal(p.observed.to_numpy(),base.observed.to_numpy())
    cols=['row_id','Date','days_since_N','P3','P7','N_bin','P3_bin','P7_bin','flux_bin','hot','observed_slog','flux_p50','flux_p90','trapezoid_weight_days']
    common=common.merge(annotation[cols],on='row_id',how='left',validate='many_to_one')
    assert common.observed_slog.notna().all()
    common['error_raw']=np.abs(common.observed-common.pred_raw);common['error_slog']=np.abs(common.observed_slog-common.pred_slog)
    common.to_parquet(DEST/'common_predictions_annotated.parquet',index=False)
    loc=errors(common);dif,s=paired(loc,['MAE_slog','MAE_raw'],'stratified_errors');concentration(dif)
    peak=peaks(common);win=budgets(native,annotation)
    summaries=[]
    for name,frame,metrics in [('errors',loc,['MAE_slog','MAE_raw']),('peak',peak,['peak_capture']),
                      ('window',win,['hot_share_signed','hot_share_positiveflux','hot_recovery_ratio','hot_common_recovery_ratio','hot_absolute_recovery_error_percent','hot_support_fraction'])]:
        for (arm,feature,stratum),g in frame.groupby(['arm','feature','stratum']):
            for metric in metrics:
                m,lo,hi,n=bootstrap_median(g[metric]);summaries.append(dict(domain=name,arm=arm,feature=feature,stratum=stratum,metric=metric,location_median=m,ci_low=lo,ci_high=hi,n_locations=n))
    pd.DataFrame(summaries).to_csv(DEST/'location_median_summaries.csv',index=False)
    dump(DEST/'run_integrity.json',dict(status='PASS',training=False,inference=False,native_rows=len(native),common_per_arm=289760,common_pairs_identical=True,
         node_thresholds='Frozen central protocol; all missing weather/N bins retained',source_protocol_sha256=sha(OUT/'analysis_protocol.json'),script_sha256=sha(__file__)))
    print('Completed event errors, peak capture and hot-window recovery; no training/inference',flush=True)

if __name__=='__main__':main()
