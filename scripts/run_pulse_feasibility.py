"""Actually run fixed-parameter held-location tests of the N2O pulse premise.

Usage: python scripts/run_pulse_feasibility.py [--stage main|sensitivity|all]
Prepare inputs with prepare_pulse_feasibility.py first. No test-set tuning.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("MKL_NUM_THREADS","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             r2_score, mean_squared_error, mean_absolute_error)
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"/"pulse_feasibility_20261017"
Y="N2O gN/ha/d"
KEY=["SiteID","Exp Unit ID","Treatment ID"]
STATIC_FEATURES=["Latitude decimal deg","Longitude decimal deg","Elevation m","MAP mm","MAT degC","doy_sin","doy_cos","crop_group"]
RNG_SEED=20261017
PARAMS=dict(max_iter=140,learning_rate=.07,max_leaf_nodes=15,min_samples_leaf=80,
            l2_regularization=2.,max_bins=127,early_stopping=False,random_state=RNG_SEED)


def slog(y):return np.sign(y)*np.log1p(np.abs(y))
def inv_slog(z):return np.sign(z)*np.expm1(np.abs(z))


def classification_metrics(y,p,p0):
    two=np.unique(y).size==2
    b=brier_score_loss(y,p); b0=brier_score_loss(y,np.full(len(y),p0))
    return dict(n=len(y),n_positive=int(y.sum()),n_negative=int(len(y)-y.sum()),
        prevalence=float(np.mean(y)),AP=float(average_precision_score(y,p)) if two else np.nan,
        AUC=float(roc_auc_score(y,p)) if two else np.nan,Brier=b,
        Brier_train_constant=b0,Brier_skill=1-b/b0 if b0>1e-12 else np.nan,
        discrimination_status="two_classes" if two else "single_class_NA")


def regression_metrics(y,z,pz):
    pred=inv_slog(pz)
    high=y>=5
    return dict(R2_slog=r2_score(z,pz),R2_raw=r2_score(y,pred),
        RMSE_raw=float(np.sqrt(mean_squared_error(y,pred))),MAE_raw=mean_absolute_error(y,pred),
        RMSE_high=float(np.sqrt(mean_squared_error(y[high],pred[high]))) if high.any() else np.nan,
        RMSE_background=float(np.sqrt(mean_squared_error(y[~high],pred[~high]))) if (~high).any() else np.nan)


def feature_sets(d,config):
    # Prefer explicitly exported input lists. These are distinct from label lists.
    if "feature_sets" in config:
        static=config["feature_sets"]["season_static"]
        weather=config["feature_sets"]["weather"]
        events=config["feature_sets"]["events"]
    else:
        static=STATIC_FEATURES
        events=[c for c in config["feature_columns"] if c!="source_N_event_count"]
        management={"days_since_N","last_N","N30","N90","N365","has_known_N_history"}
        weather=[c for c in events if c not in management]
    flags=[c for c in events if c not in weather and ("history" in c.lower() or "available" in c.lower())]
    return {"season_static":static,"weather":weather,
            "weather_flags":list(dict.fromkeys(weather+flags)),"events":events}


def encode(train,test,columns):
    cat=[c for c in columns if not pd.api.types.is_numeric_dtype(train[c])]
    num=[c for c in columns if c not in cat]
    trans=ColumnTransformer([("numeric","passthrough",num),
        ("categorical",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat)],
        remainder="drop",sparse_threshold=0)
    a=train[columns].copy();b=test[columns].copy()
    for c in cat:
        a[c]=a[c].fillna("__unknown__").astype(str);b[c]=b[c].fillna("__unknown__").astype(str)
    xt=trans.fit_transform(a).astype(float);xv=trans.transform(b).astype(float)
    assert not np.isinf(xt).any() and not np.isinf(xv).any()
    return xt,xv,trans


def misalign(test,dynamic_cols):
    altered=test.copy();displacements=[]
    for _,ix in test.groupby(KEY+["year"],dropna=False).groups.items():
        ordered=test.loc[ix].sort_values("Date").index.to_numpy()
        if len(ordered)<6:continue
        shifted=np.roll(ordered,len(ordered)//2)
        altered.loc[ordered,dynamic_cols]=test.loc[shifted,dynamic_cols].to_numpy()
        dt=(test.loc[ordered,"Date"].to_numpy()-test.loc[shifted,"Date"].to_numpy())/np.timedelta64(1,"D")
        displacements.extend(abs(dt).tolist())
    return altered,displacements


def run_setting(d,sets,setting,thresholds,regress=True):
    preds=[];records=[];train_records=[];shift_records=[]
    groups=sorted(d.location.unique())
    for fold,loc in enumerate(groups,1):
        tick=time.monotonic()
        train=d[d.location.ne(loc)].copy();test=d[d.location.eq(loc)].copy()
        out=test[["row_id",*KEY,"Date","year","location",Y]].copy()
        ztrain=slog(train[Y].to_numpy());ztest=slog(test[Y].to_numpy())
        out["slog_y"]=ztest
        for tau in thresholds:
            yy=(test[Y].to_numpy()>=tau).astype(int)
            pp=float((train[Y]>=tau).mean())
            out[f"p_constant_tau{tau}"]=pp
            rec=classification_metrics(yy,np.full(len(test),pp),pp)
            records.append(dict(setting=setting,location=loc,threshold=tau,model="constant",**rec))
        encoded={}
        for name,columns in sets.items():
            xt,xv,trans=encode(train,test,columns);encoded[name]=(xt,xv,trans)
            for tau in thresholds:
                # Static/coverage-only controls are needed at the primary threshold.
                if tau!=5 and name not in ["weather","events"]:continue
                ytrain=(train[Y].to_numpy()>=tau).astype(int)
                yy=(test[Y].to_numpy()>=tau).astype(int)
                pp=float(ytrain.mean())
                if np.unique(ytrain).size<2:
                    p=np.full(len(test),pp)
                    clf=None
                else:
                    clf=HistGradientBoostingClassifier(**PARAMS).fit(xt,ytrain)
                    p=clf.predict_proba(xv)[:,1]
                out[f"p_{name}_tau{tau}"]=p
                records.append(dict(setting=setting,location=loc,threshold=tau,model=name,
                    **classification_metrics(yy,p,pp)))
                if tau==5 and name=="events" and clf is not None:
                    dyn=[c for c in sets["events"] if c not in sets.get("season_static",STATIC_FEATURES)]
                    shifted,delta=misalign(test,dyn)
                    for c in columns:
                        if not pd.api.types.is_numeric_dtype(train[c]): shifted[c]=shifted[c].fillna("__unknown__").astype(str)
                    ps=clf.predict_proba(trans.transform(shifted[columns]).astype(float))[:,1]
                    out["p_events_time_misaligned_tau5"]=ps
                    shift_records.append(dict(setting=setting,location=loc,
                        median_shift_days=float(np.median(delta)) if delta else np.nan,
                        fraction_shift_ge30d=float(np.mean(np.array(delta)>=30)) if delta else np.nan,
                        **classification_metrics(yy,ps,pp)))
            if regress and name in ["season_static","weather","events"]:
                reg=HistGradientBoostingRegressor(**PARAMS).fit(xt,ztrain)
                pz=reg.predict(xv);pztrain=reg.predict(xt)
                out[f"pred_slog_{name}"]=pz
                rr=regression_metrics(test[Y].to_numpy(),ztest,pz)
                trainr=r2_score(ztrain,pztrain)
                train_records.append(dict(setting=setting,location=loc,model=name,
                    train_R2_slog=trainr,train_test_gap=trainr-rr["R2_slog"],**rr))
        preds.append(out)
        pd.DataFrame(records).to_csv(OUT/f"classification_{setting}.csv",index=False)
        pd.DataFrame(train_records).to_csv(OUT/f"regression_{setting}.csv",index=False)
        pd.DataFrame(shift_records).to_csv(OUT/f"misalignment_{setting}.csv",index=False)
        print(json.dumps({"setting":setting,"fold":fold,"of":len(groups),"location":int(loc),
            "test_n":len(test),"seconds":round(time.monotonic()-tick,1)},ensure_ascii=False),flush=True)
    predictions=pd.concat(preds,ignore_index=True)
    predictions.to_csv(OUT/f"predictions_{setting}.csv",index=False,date_format="%Y-%m-%d")
    predictions.to_parquet(OUT/f"predictions_{setting}.parquet",index=False)
    return predictions


def bootstrap_mean(vals,reps=2000):
    vals=np.asarray(vals);vals=vals[np.isfinite(vals)]
    if not len(vals):return dict(n=0,mean=np.nan,lower=np.nan,upper=np.nan,n_positive=0)
    rng=np.random.default_rng(RNG_SEED)
    samples=rng.choice(vals,size=(reps,len(vals)),replace=True).mean(axis=1)
    return dict(n=len(vals),mean=float(vals.mean()),lower=float(np.quantile(samples,.025)),
                upper=float(np.quantile(samples,.975)),n_positive=int((vals>0).sum()))


def summarize():
    summaries={};paired=[];within=[]
    for path in OUT.glob("classification_*.csv"):
        setting=path.stem.removeprefix("classification_");metrics=pd.read_csv(path)
        summaries[setting]={}
        for tau,mm in metrics.groupby("threshold"):
            summaries[setting][str(tau)]={}
            for name,gg in mm.groupby("model"):
                summaries[setting][str(tau)][name]={c:float(gg[c].mean()) for c in ["AP","AUC","Brier","Brier_skill","prevalence"]}
                summaries[setting][str(tau)][name]["valid_AP_locations"]=int(gg.AP.notna().sum())
            for a,b in [("weather","season_static"),("events","weather"),("events","weather_flags")]:
                ga=mm[mm.model.eq(a)].set_index("location");gb=mm[mm.model.eq(b)].set_index("location")
                shared=ga.index.intersection(gb.index)
                for metric in ["AP","Brier"]:
                    # Positive = improvement for both metrics.
                    delta=(ga.loc[shared,metric]-gb.loc[shared,metric])*(1 if metric=="AP" else -1)
                    if len(shared):paired.append(dict(setting=setting,threshold=tau,comparison=f"{a}_minus_{b}",metric=metric,**bootstrap_mean(delta)))
        pp=OUT/f"predictions_{setting}.parquet"
        if not pp.exists():continue
        d=pd.read_parquet(pp)
        for key,g in d.groupby(KEY+["year"],dropna=False):
            if "p_weather_tau5" not in g or "p_events_tau5" not in g:continue
            yy=(g[Y]>=5).astype(int).to_numpy()
            if len(g)<20 or yy.sum()<3 or (len(g)-yy.sum())<3:continue
            row=dict(setting=setting,SiteID=key[0],EU=key[1],Treatment=key[2],year=key[3],
                     location=g.location.iloc[0],n=len(g),prevalence=yy.mean())
            for name in ["weather","events"]:
                col=f"p_{name}_tau5"
                row[f"AP_{name}"]=average_precision_score(yy,g[col])
            if "p_events_time_misaligned_tau5" in g:
                row["AP_misaligned"]=average_precision_score(yy,g.p_events_time_misaligned_tau5)
            within.append(row)
        pooled={}
        for tau in sorted(metrics.threshold.unique()):
            yy=(d[Y]>=tau).astype(int)
            for name in ["weather","events"]:
                col=f"p_{name}_tau{tau}"
                if col in d:
                    pooled[f"{name}_tau{tau}"]={"AP":float(average_precision_score(yy,d[col])),
                        "AUC":float(roc_auc_score(yy,d[col])) if yy.nunique()==2 else None,
                        "prevalence":float(yy.mean())}
        summaries[setting]["pooled_diagnostic"]=pooled
    pd.DataFrame(paired).to_csv(OUT/"paired_location_differences.csv",index=False)
    pd.DataFrame(within).to_csv(OUT/"within_unit_year_ranking.csv",index=False)
    (OUT/"model_summary.json").write_text(json.dumps(summaries,indent=2),encoding="utf-8")


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--stage",choices=["main","sensitivity","all"],default="all")
    args=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(OUT/"model_table.csv",parse_dates=["Date"])
    if "location" not in d:d["location"]=d["location_group"]
    config=json.loads((OUT/"feature_preparation.json").read_text(encoding="utf-8"))
    d["row_id"]=np.arange(len(d));d["year"]=d.Date.dt.year
    assert d[KEY+["Date"]].duplicated().sum()==0
    assert d.location.notna().all()
    assert np.isfinite(d[Y]).all()
    sets=feature_sets(d,config)
    banned=set(KEY+[Y,"location","Date","slog_y","row_id"])
    assert not (set(sum(sets.values(),[]))&banned),set(sum(sets.values(),[]))&banned
    protocol={"parameters":PARAMS,"feature_sets":sets,"task":"held-location observed-date reconstruction",
        "main_excluded_sites":["MNMOCC","MNMOFS"],"input_table_sha256":hashlib.sha256((OUT/"model_table.csv").read_bytes()).hexdigest(),
        "no_hyperparameter_search":True,"not_a_blind_test":True}
    (OUT/"run_protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    with threadpool_limits(limits=2):
        core=d[~d.SiteID.isin(["MNMOCC","MNMOFS"])].copy()
        if args.stage in ["main","all"]:run_setting(core,sets,"primary_no_Morris",[5],True)
        if args.stage in ["sensitivity","all"]:
            reduced={k:sets[k] for k in ["weather","events"]}
            run_setting(core,reduced,"thresholds_no_Morris",[2,10],False)
            # Refit on all sites, do not merely delete or add prediction rows.
            run_setting(d,reduced,"all_sites_tau5",[5],False)
    summarize()
    print("Completed held-location feasibility tests and saved all predictions.",flush=True)


if __name__=="__main__":main()
