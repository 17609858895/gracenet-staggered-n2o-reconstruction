"""Apparent training fit vs saved leave-location-out deep-model predictions.

No fitting, optimizer, GP/HGB inference, model selection or data modification.
Only saved SAITS/BRITS states are loaded, with their own frozen train scalers.
The prespecified diagnostic uses repetition 0 and all three archived schedules.
Training locations are reused across outer folds, and training/test populations
and HGB prior construction differ. These are apparent-fit gaps, not a pure
overfitting estimate. The held-out main benchmark remains the saved 20 repeats.
"""
from __future__ import annotations

import os
for _key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_key] = '1'
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from v9_deep_data import (ROOT, BASE, OUT, LOCATIONS, METHODS, SCHEDULES,
                          load_tasks, make_input, inverse, score, sha, dump)
from v9_deep_models import build_model

DEST = OUT / 'training_fit'
REP = 0
torch.set_num_threads(1)


def readiness():
    """Do not read unfinished model states or silently omit a difficult fold."""
    rows=[]
    for outer in LOCATIONS:
        for method in METHODS:
            folder=OUT/f'outer_{outer}'/method
            expected=['model.pt','completed.json','inference_completed.json',
                      'query_predictions.parquet','config.json']
            missing=[name for name in expected if not (folder/name).is_file()]
            rows.append(dict(outer=outer,method=method,ready=not missing,missing=missing))
    return rows


def tensor_batch(parts):
    n=max(int(p['valid_mask'].any(-1).sum()) for p in parts)
    return {key:torch.from_numpy(np.stack([p[key][:n] for p in parts]))
            for key in parts[0]}


def common_indices(task, unit):
    used=np.unique(np.concatenate([task['contexts'][REP][s][unit] for s in SCHEDULES]))
    return np.setdiff1d(np.arange(task['n']),used)


def metric_rows(frame, population, outer, method):
    rows=[]
    for (schedule,group,unit,location),part in frame.groupby(
            ['schedule','group','unit','location'],sort=True):
        assert part.row_id.is_unique
        for scale,y,p in [('raw',part.observed.to_numpy(),part.pred_raw.to_numpy()),
                          ('slog',part.observed_slog.to_numpy(),part.pred_slog.to_numpy())]:
            rows.append(dict(population=population,outer=outer,method=method,
                             schedule=schedule,group=group,unit=unit,location=int(location),
                             scale=scale,n_query=len(part),**score(y,p)))
    return rows


def infer_training(model,tasks,scaling,outer,method):
    frames=[]
    with torch.inference_mode():
        for task in tasks:
            pos=np.arange(task['m'])
            inputs=[make_input(task,task['contexts'][REP][sch],scaling,pos)
                    for sch in SCHEDULES]
            imputed=model(**tensor_batch(inputs))['imputed'].numpy()
            for s,sch in enumerate(SCHEDULES):
                pred_slog=task['prior']+(imputed[s,:task['n'],:][:,pos].T*
                                         scaling['std']+scaling['mean'])
                pred_raw=inverse(pred_slog.astype(np.float64))
                assert np.isfinite(pred_raw).all()
                for u in range(task['m']):
                    ix=common_indices(task,u)
                    assert len(ix)>0
                    assert not any(np.intersect1d(ix,task['contexts'][REP][arm][u]).size
                                   for arm in SCHEDULES)
                    frames.append(pd.DataFrame(dict(outer=outer,method=method,rep=REP,
                        schedule=sch,group=task['group'],unit=task['units'][u],
                        location=task['location'],row_id=task['row_id'][u,ix],
                        observed=task['y'][u,ix],observed_slog=task['z'][u,ix],
                        pred_slog=pred_slog[u,ix].astype(np.float64),pred_raw=pred_raw[u,ix])))
    result=pd.concat(frames,ignore_index=True)
    assert set(result.location)==set(scaling['locations'])
    assert outer not in set(result.location)
    return result


def heldout_rep0(tasks,outer,method):
    path=OUT/f'outer_{outer}'/method/'query_predictions.parquet'
    frame=pd.read_parquet(path)
    frame=frame[frame.rep.eq(REP)&frame.is_common].copy()
    frame['observed_slog']=np.sign(frame.observed)*np.log1p(np.abs(frame.observed))
    frame['outer']=outer
    expected={}
    for task in tasks:
        for u in range(task['m']):
            expected[(task['group'],task['units'][u])]=task['row_id'][u,common_indices(task,u)]
    for sch in SCHEDULES:
        part=frame[frame.schedule.eq(sch)]
        assert part.groupby(['group','unit']).ngroups==len(expected)
        for key,g in part.groupby(['group','unit']):
            assert np.array_equal(np.sort(g.row_id),np.sort(expected[key]))
    assert set(frame.location)=={outer}
    return frame


def aggregate(unit,all_queries):
    identifiers=['population','outer','method','schedule','scale','location']
    location=unit.groupby(identifiers,sort=True).agg(
        n_units=('unit','size'),n_query=('n_query','sum'),
        R2_mean=('R2','mean'),R2_min=('R2','min'),R2_median=('R2','median'),
        RMSE_mean=('RMSE','mean'),RMSE_min=('RMSE','min'),RMSE_median=('RMSE','median'),
        MAE_median=('MAE','median')).reset_index()
    fold_rows=[]
    for key,g in location.groupby(['population','outer','method','schedule','scale'],sort=True):
        row=dict(zip(['population','outer','method','schedule','scale'],key))
        row.update(n_locations=len(g),n_unit_evaluations=int(g.n_units.sum()),
                   n_query_evaluations=int(g.n_query.sum()))
        for metric in ['R2','RMSE','MAE']:
            values=g[f'{metric}_median']
            row.update({f'{metric}_location_{stat}':float(getattr(values,stat)())
                        for stat in ['mean','min','median']})
        fold_rows.append(row)
    folds=pd.DataFrame(fold_rows)
    train=folds[folds.population.eq('apparent_training')].drop(columns='population')
    test=folds[folds.population.eq('heldout_rep0')].drop(columns='population')
    comparison=train.merge(test,on=['outer','method','schedule','scale'],suffixes=('_train','_heldout'),
                           validate='one_to_one')
    for metric in ['R2','RMSE','MAE']:
        comparison[f'apparent_gap_{metric}']=(comparison[f'{metric}_location_median_train']-
            comparison[f'{metric}_location_median_heldout'])
    summaries=[]
    for key,g in folds.groupby(['population','method','schedule','scale'],sort=True):
        row=dict(zip(['population','method','schedule','scale'],key))
        row.update(n_outer_models=len(g),n_location_evaluations=int(g.n_locations.sum()),
                   n_unit_evaluations=int(g.n_unit_evaluations.sum()))
        for metric in ['R2','RMSE','MAE']:
            for stat in ['mean','min','median']:
                row[f'{metric}_outer_{stat}']=float(getattr(g[f'{metric}_location_median'],stat)())
        summaries.append(row)
    gap_summary=[]
    for key,g in comparison.groupby(['method','schedule','scale'],sort=True):
        row=dict(zip(['method','schedule','scale'],key))
        for metric in ['R2','RMSE','MAE']:
            for stat in ['mean','min','median']:
                row[f'apparent_gap_{metric}_{stat}']=float(getattr(g[f'apparent_gap_{metric}'],stat)())
        gap_summary.append(row)
    pooled=[]
    for key,g in all_queries.groupby(['population','outer','method','schedule'],sort=True):
        for scale,y,p in [('raw',g.observed.to_numpy(),g.pred_raw.to_numpy()),
                          ('slog',g.observed_slog.to_numpy(),g.pred_slog.to_numpy())]:
            pooled.append(dict(zip(['population','outer','method','schedule'],key),
                               scale=scale,n_query=len(g),**score(y,p)))
    return location,folds,comparison,pd.DataFrame(summaries),pd.DataFrame(gap_summary),pd.DataFrame(pooled)


def run():
    ready=readiness()
    assert len(ready)==21 and all(r['ready'] for r in ready),\
        'Wait for all 21 saved states and held-out inference artifacts. No partial diagnostic is run.'
    DEST.mkdir(parents=True,exist_ok=True)
    states={str((OUT/f'outer_{o}'/m/'model.pt').relative_to(ROOT)):
            sha(OUT/f'outer_{o}'/m/'model.pt') for o in LOCATIONS for m in METHODS}
    dump(DEST/'protocol.json',dict(rep=REP,schedules=SCHEDULES,methods=METHODS,
        inference_only=True,model_selection=False,query='Exact common unselected nodes for rep 0, unchanged three-schedule union.',
        normalization='Each saved outer-model training-only scaler. Training uses the same archived nested inner-OOF HGB priors; no HGB or GP inference.',
        hierarchy='Node score per unit -> unit median per location -> median across six training locations. Held-out is the corresponding single unseen location; cross-validation summaries use seven outer models.',
        interpretation='Apparent training fit is optimistic; six training locations recur across folds, and training versus held-out populations and prior construction differ. Gaps are descriptive, not a pure overfitting statistic. Main held-out results still use 20 support repetitions.',
        gap_sign='Train minus held-out. Positive R2 gap is better apparent training fit; negative RMSE gap is better apparent training error.',
        no_confidence_intervals='No bootstrap treating repeated training locations as independent. No tuning or checkpoint selection from this diagnostic.'))
    query_frames=[]
    unit_rows=[]
    for outer in LOCATIONS:
        tr,te=load_tasks(outer)
        folder=OUT/f'outer_{outer}'
        scaling=json.loads((folder/'scaler.json').read_text(encoding='utf-8'))
        assert sorted({t['location'] for t in tr})==scaling['locations']
        assert scaling['std']>0
        for method in METHODS:
            meta=json.loads((folder/method/'completed.json').read_text(encoding='utf-8'))
            assert meta['updates']==600
            assert meta['state_sha256']==sha(folder/method/'model.pt')
            signature=meta['signature']
            assert signature['model_source']==sha(Path(__file__).with_name('v9_deep_models.py'))
            assert signature['protocol']==sha(OUT/'protocol.json')
            saved_inference=json.loads((folder/method/'inference_completed.json').read_text(encoding='utf-8'))
            assert saved_inference['state_sha256']==sha(folder/method/'model.pt')
            assert all(sha(folder/method/name)==digest
                       for name,digest in saved_inference['files'].items())
            model=build_model(method,n_steps=94,n_features=36)
            model.load_state_dict(torch.load(folder/method/'model.pt',map_location='cpu',weights_only=True))
            model.eval()
            train=infer_training(model,tr,scaling,outer,method)
            heldout=heldout_rep0(te,outer,method)
            for population,frame in [('apparent_training',train),('heldout_rep0',heldout)]:
                unit_rows.extend(metric_rows(frame,population,outer,method))
                frame['population']=population
                keep=['population','outer','method','schedule','rep','group','unit','location',
                      'row_id','observed','observed_slog','pred_slog','pred_raw']
                query_frames.append(frame[keep])
            print(f'Training-fit inference only: outer {outer}, {method}',flush=True)
    unit=pd.DataFrame(unit_rows)
    queries=pd.concat(query_frames,ignore_index=True)
    location,folds,comparison,summary,gaps,pooled=aggregate(unit,queries)
    unit.to_csv(DEST/'unit_metrics_rep0.csv',index=False)
    location.to_csv(DEST/'location_metrics_rep0.csv',index=False)
    folds.to_csv(DEST/'outer_population_metrics_rep0.csv',index=False)
    comparison.to_csv(DEST/'apparent_fit_gaps_by_outer_rep0.csv',index=False)
    summary.to_csv(DEST/'SI_training_vs_heldout_rep0.csv',index=False)
    gaps.to_csv(DEST/'apparent_fit_gap_summary_rep0.csv',index=False)
    pooled.to_csv(DEST/'pooled_by_outer_rep0.csv',index=False)
    queries.to_parquet(DEST/'query_predictions_rep0.parquet',index=False)
    note='''# Apparent training fit and held-out diagnostics

`SI_training_vs_heldout_rep0.csv` is the SI table source. For each model,
schedule and scale, it reports mean/minimum/median across outer-model scores.
Each outer training score is the median of unit-median scores over its six
training locations. Each outer held-out score is the median over units in its
one unseen location. This table is not the main 20-repetition benchmark.

`apparent_fit_gaps_by_outer_rep0.csv` retains every outer-fold descriptive gap;
`apparent_fit_gap_summary_rep0.csv` summarizes those seven gaps. Gap = training
minus held-out: a positive R2 gap or negative RMSE gap means better apparent
training fit. MAE and raw/signed-log scales are also retained.

The same frozen repetition-0 support contexts and three-schedule common
unselected query construction are used. Training inputs contain only counted
supports and each model's saved train scaler. All data nodes may have trained
the deep network through reconstruction or masked imputation, so the apparent
training fit is optimistic. Training locations recur in six outer models;
their scores are not 42 independent locations. Training and held-out response
distributions, numbers of units, and HGB prior construction differ. The gaps
therefore cannot isolate pure overfitting, and are not used to select models,
hyperparameters, epochs or support schedules. No confidence interval treats
reused training locations as independent. Main held-out results still use the
unchanged 20 support repetitions.

Other saved tables retain all units, locations, per-outer pooled values and
node-level common-query predictions. Pooling is labeled separately from
location medians. No GP/HGB inference or parameter update is performed; all
21 deep state hashes are verified before and after this diagnostic.
'''
    (DEST/'README_training_fit.md').write_text(note,encoding='utf-8')
    assert all(sha(ROOT/p)==h for p,h in states.items())
    dump(DEST/'model_sha256_before_after.json',dict(unchanged=True,states=states))
    dump(DEST/'environment.json',dict(python=sys.version,platform=platform.platform(),
        torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,threads=torch.get_num_threads()))
    dump(DEST/'source_sha256.json',{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),
        Path(__file__).with_name('v9_deep_models.py'),Path(__file__).with_name('v9_deep_data.py'),
        OUT/'protocol.json',BASE/'contexts.parquet',BASE/'data.parquet']})
    dump(DEST/'completed.json',dict(status='PASS',models_loaded=21,training_updates=0,
        rep=REP,methods=METHODS,schedules=SCHEDULES,unit_metric_rows=len(unit),query_rows=len(queries),
        all_saved_models_unchanged=True,
        files={p.name:sha(p) for p in DEST.iterdir() if p.is_file() and p.name!='completed.json'}))
    print('PASS: 21 saved models, rep 0 descriptive training-fit diagnostic; no fits.',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true',help='Inference-only diagnostic after all models finish.')
    args=parser.parse_args()
    ready=readiness()
    print(f'Saved deep-model sets ready: {sum(r["ready"] for r in ready)}/21',flush=True)
    if args.run:
        run()


if __name__=='__main__':
    main()
