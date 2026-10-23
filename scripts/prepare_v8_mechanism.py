"""Freeze the v8 descriptive mechanism protocol and annotate saved nodes.

No model fitting, inference, sampling-context generation or result selection.
"""
from pathlib import Path
import json,hashlib,platform,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/v8_mechanism_20261018'
R2=ROOT/'results/cross_unit_design_20261017_r2'
LOCATIONS=[1,2,3,5,6,8,13]
ARMS={'sync_V4':('sync','V4_GP'),'stagger20_Joint':('stagger20','JointGP'),'stagger_Joint':('stagger','JointGP')}
SEED=20261018;B=20000
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,o):Path(p).write_text(json.dumps(o,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def slog(x):return np.sign(x)*np.log1p(np.abs(x))
def bootstrap_median(values,seed=SEED):
    x=np.asarray(values,float);x=x[np.isfinite(x)]
    if not len(x):return np.nan,np.nan,np.nan,0
    if len(x)==1:return float(x[0]),np.nan,np.nan,1
    r=np.random.default_rng(seed);v=np.median(x[r.integers(0,len(x),size=(B,len(x)))],axis=1)
    return float(np.median(x)),float(np.quantile(v,.025)),float(np.quantile(v,.975)),len(x)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(analysis='Exploratory process-consistent diagnostics on frozen v7 observations/predictions',
      no_model_training=True,no_GP_inference=True,no_sampling_changes=True,
      locations=LOCATIONS,arms=ARMS,repetitions=20,seed=SEED,bootstrap_draws=B,
      stage='Protocol saved before computing new stratified errors, peaks or observational associations.',
      nitrogen_bins='Recorded days_since_N: 0–14,15–42,>42 days; nonfinite or negative stays Unknown. Unknown is never relabelled as no fertilizer.',
      precipitation_bins='P3/P7 empirical 25th,50th,75th percentiles within site-year on unique observed dates, preserving ties. Q1 <=P25;Q2 (P25,P50];Q3 (P50,P75];Q4 >P75. Empty bins retained as NA. No weather imputation.',
      flux_bins='Observed unit-year full archived common-date grid: <=P50,(P50,P90],>P90. Hot moment is strict observed >P90; ties at cutoff stay outside. Zero/negative observations retained in general errors. Positive observed hot nodes only for multiplicative peak capture; undefined denominators stay NA.',
      threshold_scope='Flux thresholds use observed labels solely for retrospective diagnostic strata, never sampling/training/deployment. Weather cutoffs use observed covariates; no residual-based deletion or tuned thresholds.',
      query='Same original is_common query, paired by unit/rep/row_id across all three arms; native unselected nodes used only for complete-window contribution reconstruction.',
      errors='Absolute raw error and signed-log error. Median across repetitions per unit, median across units per location, then median across locations. Pooled node-repetition means reported separately.',
      paired='Within-location metric differences; positive reduction=sync V4 error minus comparator error. Bootstrap locations, not node/repetitions; all7 when available, otherwise actual finite paired locations with n explicitly reported. Singleton intervals NA.',
      concentration_tests='Paired difference in MAE reduction: N0–14 minus N>42;N15–42 minus N>42;P3/P7 Q4 minus Q1;hot >P90 minus <=P50. Report both signs, no selection by significance.',
      peak_capture='Among positive observed >unit-yearP90 common-query nodes, proportion with0.5*observed<=pred_raw<=2*observed. Same hierarchical aggregation and paired location bootstrap.',
      budgets='Actual observed-date trapezoidal node weights. Hot contribution=sum(w*y*hot), share of signed reference window only if total>0; positive-flux denominator also supplied. Recovery=sum(w*pred*hot)/true_hot; no clipping, overrecovery/negative recovery retained. Selected supports inserted from original observations. Also common-unmeasured hot contribution and direct-support contribution are saved.',
      observational='Unit-year mean removed separately on raw/signed-log scales; same-siteyear simultaneous cross-unit correlations and actual-calendar-lag shared-series ACF. No model used. Same source observations do not constitute independent external validation.',
      corrections='Saved rep0 posterior decomposition only;3schedules. Absolute shared signed-log correction by identical event/weather strata; no new inference. SHAP contrast refers only to saved HGB prior associations.',
      inference_boundaries='Exploratory, correlated strata; percentile intervals are descriptive, no familywise discovery claim; process-consistent only, no causal or daily/annual truth claim.',
      plotting='nature_new exact data-series colors, regular Arial, white, visible ticks,180mm,600dpi PNG+PDF,fresh independent panels. All quantitative panels Python; no ImageGen.')
    if (OUT/'analysis_protocol.json').exists():
        old=json.loads((OUT/'analysis_protocol.json').read_text(encoding='utf-8'))
        assert old==protocol,'Do not silently change the frozen v8 diagnostic protocol'
    dump(OUT/'analysis_protocol.json',protocol)
    inventory=[]
    for folder in ['04_论文设计','figures/v7_polished_20261018','results']:
        for p in sorted((ROOT/folder).iterdir(),key=lambda p:p.stat().st_mtime,reverse=True):
            inventory.append(dict(directory=folder,name=p.name,is_dir=p.is_dir(),modified_local=pd.Timestamp(p.stat().st_mtime,unit='s').isoformat()))
    pd.DataFrame(inventory).to_csv(OUT/'initial_mtime_inventory.csv',index=False,encoding='utf-8-sig')
    d=pd.read_parquet(R2/'data.parquet').copy();d=d.rename(columns={'location_group':'location'})
    assert len(d)==23724 and d.unit.nunique()==444 and d.group.nunique()==30
    z=pd.to_numeric(d.days_since_N,errors='coerce')
    d['N_bin']=np.select([z.between(0,14),z.between(15,42),z.gt(42)],['0–14 d','15–42 d','>42 d'],default='Unknown')
    thresholds=[]
    for feature in ['P3','P7']:
        # All units at one station/date share weather; never weight weather by unit count.
        assert d.groupby(['group','Date'])[feature].nunique(dropna=True).max()<=1
        weather=d[['group','Date',feature]].drop_duplicates(['group','Date'])
        cut=weather.groupby('group')[feature].quantile([.25,.5,.75]).unstack()
        cut.columns=['p25','p50','p75'];cut.index.name='group'
        for group,row in cut.iterrows():thresholds.append(dict(group=group,feature=feature,**row.to_dict()))
        d[feature+'_bin']='Unknown'
        for group,ids in d.groupby('group').groups.items():
            v=d.loc[ids,feature];c=cut.loc[group].to_numpy(float)
            good=v.notna()&np.isfinite(v)
            if np.isfinite(c).all():
                labels=np.array(['Q1','Q2','Q3','Q4'])[np.searchsorted(c,v[good].to_numpy(),side='left')]
                d.loc[v[good].index,feature+'_bin']=labels
    flux=d.groupby('unit')['N2O gN/ha/d'].quantile([.5,.9]).unstack();flux.columns=['flux_p50','flux_p90']
    d=d.join(flux,on='unit')
    d['hot']=d['N2O gN/ha/d'].gt(d.flux_p90)
    d['flux_bin']=np.select([d['N2O gN/ha/d'].le(d.flux_p50),d['N2O gN/ha/d'].le(d.flux_p90)],['≤P50','P50–P90'],default='>P90')
    d['observed_slog']=slog(d['N2O gN/ha/d'].to_numpy())
    d['trapezoid_weight_days']=0.
    for unit,ids in d.groupby('unit').groups.items():
        one=d.loc[ids].sort_values('Date');t=(one.Date-one.Date.iloc[0]).dt.total_seconds().to_numpy()/86400
        w=np.zeros(len(t));dt=np.diff(t);assert (dt>0).all();w[:-1]+=dt/2;w[1:]+=dt/2
        d.loc[one.index,'trapezoid_weight_days']=w
    d.to_parquet(OUT/'node_annotations.parquet',index=False)
    flux.to_csv(OUT/'unit_year_flux_thresholds.csv');pd.DataFrame(thresholds).to_csv(OUT/'site_year_rainfall_thresholds.csv',index=False)
    counts=[]
    for feature in ['N_bin','P3_bin','P7_bin','flux_bin']:
        a=d.groupby(['location',feature],dropna=False).agg(n_nodes=('row_id','size'),n_units=('unit','nunique'),n_groups=('group','nunique')).reset_index().rename(columns={feature:'stratum'})
        a['feature']=feature;counts.append(a)
    pd.concat(counts,ignore_index=True).to_csv(OUT/'annotation_counts_by_location.csv',index=False)
    paths=[R2/'data.parquet',R2/'contexts.parquet',R2/'protocol.json',ROOT/'results/v6_figure_extensions_20261018/information_borrowing/query_decomposition_rep0.parquet',ROOT/'04_论文设计/论文框架_v7_图证整合与HGB解释_20261018.md']
    paths+=sorted(R2.glob('outer_*/query_predictions.parquet'))+sorted(R2.glob('outer_*/JointGP_parameters.json'))
    paths+=sorted((ROOT/'results/v7_hgb_shap_20261018').rglob('*.joblib'))
    dump(OUT/'frozen_source_sha256.json',{str(p.relative_to(ROOT)):sha(p) for p in paths})
    dump(OUT/'environment.json',dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__))
    print('Prepared frozen v8 protocol and23724 annotated saved nodes; no fitting or inference',flush=True)

if __name__=='__main__':main()
