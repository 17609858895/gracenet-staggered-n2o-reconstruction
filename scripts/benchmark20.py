"""20 actual regressors, held-location N2O benchmark; fixed shared local contexts.

Run: python scripts/benchmark20.py --prepare
     python scripts/benchmark20.py --run --workers 3
     python scripts/benchmark20.py --summarize
Models fit signed-log flux with common events inputs; no hyperparameter selection
on outer locations. k=10 is per unit-year, retrospective reconstruction, not forecast.
"""
from __future__ import annotations
import os
for _var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_var] = '1'
import argparse, concurrent.futures, hashlib, importlib.metadata, json, platform, time, traceback, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import r2_score
from sklearn.base import BaseEstimator, RegressorMixin

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'benchmark20_20261017'
SRC = ROOT / 'results' / 'pulse_feasibility_20261017'
Y = 'N2O gN/ha/d'
KEY = ['SiteID','Exp Unit ID','Treatment ID']
SEED, K, REPS = 20261017, 10, 20
MODELS = ['OLS','Ridge','Lasso','ElasticNet','BayesianRidge','Huber','PLS',
          'KNN','LinearSVR','NystromKRR','DecisionTree','RandomForest','ExtraTrees',
          'AdaBoost','GradientBoosting','HistGradientBoosting','XGBoost','LightGBM','CatBoost','MLP']

class StableOLS(RegressorMixin, BaseEstimator):
    """Unpenalized least squares with an explicit numerical rank tolerance.

    Train-fold collinearity of static site covariates otherwise generates huge
    coefficients and exp overflow. The tolerance is fixed, not test-selected.
    """
    def __init__(self, rcond=1e-8):
        self.rcond=rcond
    def fit(self,X,y):
        from scipy.linalg import lstsq
        self.xmean_=np.mean(X,axis=0); self.ymean_=np.mean(y)
        self.coef_,_,self.rank_,_=lstsq(X-self.xmean_,y-self.ymean_,cond=self.rcond)
        self.intercept_=self.ymean_-self.xmean_@self.coef_
        return self
    def predict(self,X):
        return X@self.coef_+self.intercept_

def slog(y):
    return np.sign(y)*np.log1p(np.abs(y))

def inverse(z):
    with np.errstate(over='raise', invalid='raise'):
        return np.sign(z)*np.expm1(np.abs(z))

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')

def score(y,p):
    y,p=np.asarray(y),np.asarray(p)
    den=np.sum((y-y.mean())**2)
    return {'R2':float(1-np.sum((y-p)**2)/den) if den>0 else np.nan,
            'RMSE':float(np.sqrt(np.mean((y-p)**2))), 'MAE':float(np.mean(np.abs(y-p)))}

def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'protocol.json').exists():
        old=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
        for filename,key in [('data.parquet','data_sha256'),('context_manifest.parquet','context_sha256')]:
            if not (OUT/filename).exists() or hashlib.sha256((OUT/filename).read_bytes()).hexdigest()!=old[key]:
                raise ValueError(f'Frozen input altered: {filename}; preserve this run and use a new output directory.')
        print('Using existing frozen data/context manifests; create a separate run directory for changed source data.',flush=True)
        return
    d=pd.read_parquet(SRC/'model_table.parquet') if (SRC/'model_table.parquet').exists() else pd.read_csv(SRC/'model_table.csv',low_memory=False)
    d['Date']=pd.to_datetime(d['Date'])
    d=d[~d.SiteID.isin(['MNMOCC','MNMOFS'])].reset_index(drop=True)
    d['row_id']=np.arange(len(d))
    d['year']=d.Date.dt.year
    d['unit']=d[KEY+['year']].astype(str).agg('|'.join,axis=1)
    features=json.loads((SRC/'run_protocol.json').read_text(encoding='utf-8'))['feature_sets']['events']
    d[KEY+['Date','location_group',Y,'row_id','year','unit']+features].loc[:,lambda x:~x.columns.duplicated()].to_parquet(OUT/'data.parquet',index=False)
    rng=np.random.default_rng(SEED)
    context,inventory=[],[]
    for unit,g in d.groupby('unit',sort=True):
        g=g.sort_values('Date')
        if len(g)<30 or (g.Date.max()-g.Date.min()).days<120: continue
        inventory.append(dict(unit=unit,location=g.location_group.iloc[0],n=len(g),span=(g.Date.max()-g.Date.min()).days))
        for rep in range(REPS):
            idx=np.sort(rng.choice(len(g),K,replace=False))
            for order,j in enumerate(idx):
                context.append(dict(unit=unit,rep=rep,k=K,order=order,row_id=int(g.row_id.iloc[j]),Date=str(g.Date.iloc[j].date())))
    pd.DataFrame(context).to_parquet(OUT/'context_manifest.parquet',index=False)
    pd.DataFrame(inventory).to_csv(OUT/'dense_units.csv',index=False)
    protocol=dict(seed=SEED,k=K,repetitions=REPS,models=MODELS,features=features,
      n=len(d),sites=d.SiteID.nunique(),locations=d.location_group.nunique(),dense_units=len(inventory),
      context_sha256=hashlib.sha256((OUT/'context_manifest.parquet').read_bytes()).hexdigest(),
      data_sha256=hashlib.sha256((OUT/'data.parquet').read_bytes()).hexdigest(),
      input_setting='Common weather, seasonal/static descriptors and exact-key N event features; no local labels in prior. No globally imputed process states.',
      target='sign(y)*log1p(abs(y)); raw point is inverse of transformed point, not raw conditional mean',
      validation='14 leave-one-operational-location-out folds; train-only imputation, scaling and category dictionary; no outer test tuning; fixed configurations screening',
      sparse='k=10 measured dates per Site x EU x Treatment x year. Same 20 random contexts for all models. Score unvisited real observations only. Context dates can lie on both sides; retrospective.',
      controls=['LIN: raw-flux linear interpolation, flat beyond anchors','PCHIP: raw-flux shape-preserving interpolation, flat beyond anchors'],
      correction=['OFFSET: median local signed-log residual','HYBRID: linearly interpolated signed-log residual, flat beyond anchors'],
      budget='Trapezoid on actual observed dates, compared with trapezoid of all actual observations; observation-window reference, not measured true daily/annual budget. ZERO never inserts known anchors.',
      summary='Sparse repetitions median within unit, then median units within location, then median locations. Paired uncertainty resamples locations. Pooled scores separately named.',
      versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','xgboost','lightgbm','catboost']},python=platform.python_version())
    dump(OUT/'protocol.json',protocol)
    print(json.dumps({k:protocol[k] for k in ['n','sites','locations','dense_units','context_sha256']},ensure_ascii=False),flush=True)

def estimator(name):
    from sklearn.linear_model import LinearRegression,Ridge,Lasso,ElasticNet,BayesianRidge,HuberRegressor
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.svm import LinearSVR
    from sklearn.kernel_approximation import Nystroem
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor,AdaBoostRegressor,GradientBoostingRegressor,HistGradientBoostingRegressor
    from sklearn.neural_network import MLPRegressor
    r=SEED
    models={
      'OLS':lambda:StableOLS(), 'Ridge':lambda:Ridge(alpha=30),
      'Lasso':lambda:Lasso(alpha=.005,max_iter=3000),
      'ElasticNet':lambda:ElasticNet(alpha=.01,l1_ratio=.5,max_iter=3000),
      'BayesianRidge':lambda:BayesianRidge(),
      'Huber':lambda:HuberRegressor(epsilon=1.35,alpha=1,max_iter=500),
      'PLS':lambda:PLSRegression(n_components=10,scale=False,max_iter=500),
      'KNN':lambda:KNeighborsRegressor(n_neighbors=40,weights='distance',n_jobs=1),
      'LinearSVR':lambda:LinearSVR(C=.1,epsilon=.1,loss='squared_epsilon_insensitive',dual=False,max_iter=4000,random_state=r),
      'NystromKRR':lambda:make_pipeline(Nystroem(kernel='rbf',gamma=.02,n_components=128,random_state=r),Ridge(alpha=1)),
      'DecisionTree':lambda:DecisionTreeRegressor(max_depth=8,min_samples_leaf=40,random_state=r),
      'RandomForest':lambda:RandomForestRegressor(n_estimators=160,max_depth=14,min_samples_leaf=15,max_features=.8,n_jobs=1,random_state=r),
      'ExtraTrees':lambda:ExtraTreesRegressor(n_estimators=160,max_depth=16,min_samples_leaf=12,max_features=.8,n_jobs=1,random_state=r),
      'AdaBoost':lambda:AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=3,min_samples_leaf=40),n_estimators=120,learning_rate=.03,loss='linear',random_state=r),
      'GradientBoosting':lambda:GradientBoostingRegressor(n_estimators=200,learning_rate=.05,max_depth=3,min_samples_leaf=60,subsample=.8,random_state=r),
      'HistGradientBoosting':lambda:HistGradientBoostingRegressor(max_iter=250,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=5,max_bins=127,early_stopping=False,random_state=r),
      'MLP':lambda:MLPRegressor(hidden_layer_sizes=(32,16),alpha=.1,learning_rate_init=.001,max_iter=100,batch_size=256,early_stopping=False,tol=1e-4,random_state=r)}
    if name=='XGBoost':
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=350,max_depth=5,learning_rate=.04,min_child_weight=20,subsample=.8,colsample_bytree=.8,reg_lambda=10,n_jobs=1,tree_method='hist',random_state=r)
    if name=='LightGBM':
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=350,num_leaves=15,learning_rate=.04,min_child_samples=80,reg_lambda=10,verbosity=-1,n_jobs=1,random_state=r)
    if name=='CatBoost':
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=350,depth=6,learning_rate=.04,l2_leaf_reg=10,loss_function='RMSE',thread_count=1,verbose=False,allow_writing_files=False,random_seed=r)
    return models[name]()

def preprocessing(d,features):
    num=[c for c in features if pd.api.types.is_numeric_dtype(d[c])]
    cat=[c for c in features if c not in num]
    return ColumnTransformer([
       ('numeric',make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler()),num),
       ('category',make_pipeline(SimpleImputer(strategy='constant',fill_value='__unknown__'),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),cat)],sparse_threshold=0)

def run_model(name):
    start=time.time(); dest=OUT/name; dest.mkdir(exist_ok=True)
    cfg=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    params=json.loads(json.dumps(estimator(name).get_params(deep=True),default=str))
    signature=dict(data_sha256=cfg['data_sha256'],context_sha256=cfg['context_sha256'],features=cfg['features'],seed=SEED,k=K,repetitions=REPS,parameters=params)
    sigpath=dest/'cache_signature.json'
    if sigpath.exists():
        if json.loads(sigpath.read_text(encoding='utf-8'))!=signature:
            raise ValueError(f'{name}: input/parameter signature changed; preserve the old run and use a new directory.')
    elif list(dest.glob('fold_*.npz')):
        raise ValueError(f'{name}: unsigned legacy cache; independently audit it before reuse.')
    else: dump(sigpath,signature)
    if (dest/'completed.json').exists(): return name,'cached'
    d=pd.read_parquet(OUT/'data.parquet'); features=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))['features']
    z=slog(d[Y].to_numpy()); pz=np.full(len(d),np.nan); rows=[]; allwarnings=[]
    dump(dest/'parameters.json',estimator(name).get_params(deep=True))
    try:
        for loc in sorted(d.location_group.unique()):
            t=time.time(); tr=d.location_group.ne(loc).to_numpy(); te=~tr
            cache=dest/f'fold_{loc}.npz'
            if cache.exists():
                saved=np.load(cache); pz[te]=saved['pz']; rows.append(json.loads((dest/f'fold_{loc}.json').read_text()))
                continue
            pre=preprocessing(d.loc[tr],features)
            xt=pre.fit_transform(d.loc[tr,features]); xv=pre.transform(d.loc[te,features])
            model=estimator(name)
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter('always'); model.fit(xt,z[tr])
                pz[te]=np.asarray(model.predict(xv)).ravel(); trainp=np.asarray(model.predict(xt)).ravel()
            for w in ws: allwarnings.append(dict(location=loc,category=w.category.__name__,message=str(w.message)))
            pr=inverse(pz[te]); s=score(z[te],pz[te]); raw=score(d.loc[te,Y].to_numpy(),pr)
            row=dict(model=name,location=loc,n=int(te.sum()),train_R2_slog=score(z[tr],trainp)['R2'],seconds=time.time()-t,
                     **{key+'_slog':v for key,v in s.items()},**{key+'_raw':v for key,v in raw.items()})
            rows.append(row); np.savez_compressed(cache,pz=pz[te]); dump(dest/f'fold_{loc}.json',row)
            print(f'{name} {loc}: R2_log={s["R2"]:.3f}, R2_raw={raw["R2"]:.3f} ({time.time()-t:.1f}s)',flush=True)
        pd.DataFrame(rows).to_csv(dest/'location_metrics.csv',index=False)
        pred=d[['row_id','Date','unit','location_group',Y]].copy(); pred['pred_slog']=pz; pred['pred_raw']=inverse(pz)
        pred.to_parquet(dest/'predictions.parquet',index=False)
        dump(dest/'warnings.json',allwarnings)
        sparse_evaluation(name,d,pz,dest)
        dump(dest/'completed.json',dict(model=name,seconds=time.time()-start,warnings=len(allwarnings),folds=len(rows)))
        return name,'complete'
    except Exception:
        (dest/'error.txt').write_text(traceback.format_exc(),encoding='utf-8'); print(name,'FAILED',traceback.format_exc(),flush=True)
        return name,'FAILED'

def sparse_evaluation(name,d,pz,dest):
    manifest=pd.read_parquet(OUT/'context_manifest.parquet')
    dense=pd.read_csv(OUT/'dense_units.csv').unit.tolist(); lookup=manifest.groupby(['unit','rep']).row_id.apply(list).to_dict()
    rows=[]; sums={}
    for unit,g in d[d.unit.isin(dense)].groupby('unit',sort=True):
        g=g.sort_values('Date'); ids=g.row_id.to_numpy(); t=(g.Date-g.Date.min()).dt.days.to_numpy(float)
        y=g[Y].to_numpy(); z=slog(y); prior=pz[ids]; ref=np.trapz(y,t); loc=g.location_group.iloc[0]
        index={int(v):i for i,v in enumerate(ids)}
        for rep in range(REPS):
            ix=np.array([index[v] for v in lookup[(unit,rep)]]); ev=np.ones(len(g),bool); ev[ix]=False
            residual=z[ix]-prior[ix]
            lin=np.interp(t,t[ix],y[ix]); xp=np.clip(t,t[ix[0]],t[ix[-1]])
            pchip=PchipInterpolator(t[ix],y[ix])(xp)
            predictions={'ZERO':prior.copy(),'OFFSET':prior+np.median(residual),'HYBRID':prior+np.interp(t,t[ix],residual),
                         'LIN':slog(lin),'PCHIP':slog(pchip)}
            for method,pp in predictions.items():
                pp=pp.copy()
                if method!='ZERO': pp[ix]=z[ix]
                yp=inverse(pp); a=score(z[ev],pp[ev]); b=score(y[ev],yp[ev]); budget=np.trapz(yp,t)
                rows.append(dict(model=name,method=method,unit=unit,location=loc,rep=rep,k=K,n_evaluation=int(ev.sum()),
                   **{key+'_slog':v for key,v in a.items()},**{key+'_raw':v for key,v in b.items()},
                   budget_APE=abs(budget-ref)/abs(ref)*100 if ref!=0 else np.nan,reference_budget=ref,pred_budget=budget))
                for scale,truth,pred in [('slog',z[ev],pp[ev]),('raw',y[ev],yp[ev])]:
                    key=(method,scale)
                    v=np.array([len(truth),truth.sum(),np.sum(truth**2),np.sum((truth-pred)**2),np.sum(np.abs(truth-pred))])
                    sums[key]=sums.get(key,np.zeros(5))+v
    R=pd.DataFrame(rows); R.to_parquet(dest/'sparse_runs.parquet',index=False)
    metrics=['R2_slog','R2_raw','RMSE_slog','RMSE_raw','MAE_slog','MAE_raw','budget_APE']
    U=R.groupby(['model','method','location','unit'])[metrics].median().reset_index()
    U.to_csv(dest/'sparse_unit_metrics.csv',index=False)
    L=U.groupby(['model','method','location'])[metrics].median().reset_index()
    L.to_csv(dest/'sparse_location_metrics.csv',index=False)
    pooled=[]
    for (method,scale),(n,sy,syy,sse,sae) in sums.items():
        pooled.append(dict(model=name,method=method,scale=scale,n_repeated_unvisited=n,R2=1-sse/(syy-sy*sy/n),RMSE=np.sqrt(sse/n),MAE=sae/n))
    pd.DataFrame(pooled).to_csv(dest/'sparse_pooled.csv',index=False)

def summarize():
    locations=[]; sparse=[]; pools=[]; summary=[]; errors=[]
    d=pd.read_parquet(OUT/'data.parquet'); z=slog(d[Y].to_numpy())
    for name in MODELS:
        dest=OUT/name
        if not (dest/'completed.json').exists():
            errors.append(dict(model=name,error=(dest/'error.txt').read_text(encoding='utf-8') if (dest/'error.txt').exists() else 'incomplete')); continue
        L=pd.read_csv(dest/'location_metrics.csv'); locations.append(L)
        S=pd.read_csv(dest/'sparse_location_metrics.csv'); sparse.append(S)
        P=pd.read_csv(dest/'predictions.parquet') if False else pd.read_parquet(dest/'predictions.parquet')
        pool_s=score(z,P.pred_slog.to_numpy()); pool_r=score(d[Y].to_numpy(),P.pred_raw.to_numpy())
        row=dict(model=name,zero_pooled_R2_slog=pool_s['R2'],zero_pooled_R2_raw=pool_r['R2'],zero_pooled_RMSE_raw=pool_r['RMSE'],zero_median_location_R2_slog=L.R2_slog.median(),zero_median_location_R2_raw=L.R2_raw.median(),zero_positive_locations_slog=int((L.R2_slog>0).sum()),train_R2_slog_median=L.train_R2_slog.median())
        for method in ['ZERO','OFFSET','HYBRID','LIN','PCHIP']:
            for metric in ['R2_slog','R2_raw','budget_APE']:
                row['sparse_'+method+'_'+metric]=S.loc[S.method.eq(method),metric].median()
        summary.append(row); pools.append(pd.read_csv(dest/'sparse_pooled.csv'))
    if summary:
        pd.DataFrame(summary).to_csv(OUT/'summary20.csv',index=False)
        pd.concat(locations).to_csv(OUT/'all_location_metrics.csv',index=False)
        pd.concat(sparse).to_csv(OUT/'all_sparse_location_metrics.csv',index=False)
        pd.concat(pools).to_csv(OUT/'all_sparse_pooled.csv',index=False)
    dump(OUT/'failures.json',errors)
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
    print('Completed',len(summary),'of',len(MODELS),'failures/incomplete',len(errors),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--prepare',action='store_true'); parser.add_argument('--run',action='store_true'); parser.add_argument('--summarize',action='store_true'); parser.add_argument('--workers',type=int,default=3); parser.add_argument('--models',nargs='+',default=MODELS)
    args=parser.parse_args()
    if args.prepare: prepare()
    if args.run:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
            for result in executor.map(run_model,args.models): print(result,flush=True)
    if args.summarize: summarize()
