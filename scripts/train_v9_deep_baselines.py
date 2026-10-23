"""Train only SAITS/BRITS; evaluate on the original frozen outer task.

Usage: python scripts/train_v9_deep_baselines.py --run --workers 2
The script never imports, fits, or predicts with a GP or HGB model.
"""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
import argparse, concurrent.futures, json, platform, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from v9_deep_data import (ROOT, BASE, OUT, PRIOR, LOCATIONS, SCHEDULES, METHODS,
    SEED, STEPS, BATCH, LR, K, REPS, load_tasks, scaler, make_input, episodes,
    sha, dump, inverse, score, prepare)
from v9_deep_models import build_model, model_config

torch.set_num_threads(1)
torch.set_default_dtype(torch.float32)

def tensor_batch(parts):
    # Batch-local removal of trailing structural padding changes no real input.
    real_n=max(int(p['valid_mask'].any(-1).sum()) for p in parts)
    return {key:torch.from_numpy(np.stack([p[key][:real_n] for p in parts])) for key in parts[0]}

def initialize(method, outer):
    family='SAITS' if method=='SAITS' else 'BRITS'
    seed=SEED+outer+(0 if family=='SAITS' else 1000)
    torch.manual_seed(seed)
    model=build_model(method,n_steps=94,n_features=36)
    return model, seed

def train_one(method, outer, tasks, scaling, stream, dest):
    folder=dest/method;folder.mkdir(parents=True,exist_ok=True)
    model, seed=initialize(method,outer)
    config=model_config(method,n_steps=94,n_features=36)
    signature=dict(protocol=sha(OUT/'protocol.json'),model_source=sha(Path(__file__).with_name('v9_deep_models.py')),
                   data_source=sha(Path(__file__).with_name('v9_deep_data.py')),
                   trainer_source=sha(__file__),outer=outer,method=method,seed=seed,config=config)
    completed=folder/'completed.json'
    if completed.exists():
        record=json.loads(completed.read_text(encoding='utf-8'))
        assert record['signature']==signature
        assert sha(folder/'model.pt')==record['state_sha256']
        model.load_state_dict(torch.load(folder/'model.pt',weights_only=True))
        print(f'outer{outer} {method}: saved model reused',flush=True)
        return model
    torch.save(model.state_dict(),folder/'initial_state.pt') if not (folder/'initial_state.pt').exists() else None
    dump(folder/'config.json',signature)
    optimizer=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=.0001)
    history=[];start=0;checkpoint=folder/'checkpoint.pt'
    if checkpoint.exists():
        cp=torch.load(checkpoint,weights_only=False)
        assert cp['signature']==signature
        model.load_state_dict(cp['model']);optimizer.load_state_dict(cp['optimizer'])
        torch.set_rng_state(cp['torch_rng']);start=cp['step'];history=cp['history']
    start_time=time.time();model.train()
    for step in range(start,STEPS):
        records=stream[step*BATCH:(step+1)*BATCH]
        parts=[make_input(tasks[e['task_index']],tasks[e['task_index']]['contexts'][e['rep']][e['schedule']],
                          scaling,e['positions'],training=True) for e in records]
        batch=tensor_batch(parts);optimizer.zero_grad(set_to_none=True)
        result=model(**batch);loss=result['loss']
        assert torch.isfinite(loss),f'nonfinite loss at {step}'
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        assert torch.isfinite(norm),f'nonfinite gradient at {step}'
        optimizer.step()
        history.append(dict(step=step+1,loss=float(loss.detach()),
                            ort_loss=float(result['ort_loss'].detach()),mit_loss=float(result['mit_loss'].detach()),
                            consistency_loss=float(result['consistency_loss'].detach()),grad_norm=float(norm)))
        if (step+1)%100==0:
            pd.DataFrame(history).to_csv(folder/'training.csv',index=False)
            torch.save(dict(signature=signature,model=model.state_dict(),optimizer=optimizer.state_dict(),
                            step=step+1,history=history,torch_rng=torch.get_rng_state()),checkpoint)
            tail=np.mean([r['loss'] for r in history[-50:]])
            print(f'outer{outer} {method} {step+1}/{STEPS}: loss50={tail:.5f}, {time.time()-start_time:.1f}s',flush=True)
    torch.save(model.state_dict(),folder/'model.pt')
    torch.save(optimizer.state_dict(),folder/'optimizer_final.pt')
    pd.DataFrame(history).to_csv(folder/'training.csv',index=False)
    dump(completed,dict(signature=signature,state_sha256=sha(folder/'model.pt'),
        initial_state_sha256=sha(folder/'initial_state.pt'),parameter_count=sum(p.numel() for p in model.parameters()),
        seconds=time.time()-start_time,updates=len(history),
        first50_loss=float(np.mean([r['loss'] for r in history[:50]])),
        final50_loss=float(np.mean([r['loss'] for r in history[-50:]]))))
    return model

def native_frames(task, rep, sch, method, pred):
    m,n=task['m'],task['n'];support=task['contexts'][rep][sch]
    raw=inverse(pred.astype(np.float64));assert np.isfinite(raw).all()
    rows=[];frames=[]
    for u in range(m):
        native=np.setdiff1d(np.arange(n),support[u])
        common=np.setdiff1d(np.arange(n),np.unique(np.concatenate([task['contexts'][rep][s][u] for s in SCHEDULES])))
        ref=float(task['w']@task['y'][u]);complete=raw[u].copy();complete[support[u]]=task['y'][u,support[u]]
        budget=float(task['w']@complete);den=float(task['w']@np.abs(task['y'][u]))
        row=dict(group=task['group'],unit=task['units'][u],location=task['location'],rep=rep,
                 schedule=sch,method=method,n_common=len(common),n_native=len(native),
                 reference_budget=ref,pred_budget=budget,budget_AE=abs(budget-ref),
                 budget_APE=100*abs(budget-ref)/abs(ref) if ref else np.nan,
                 budget_bias=budget-ref,budget_NAE_absflux=abs(budget-ref)/den if den else np.nan)
        for scope,ix in [('common',common),('native',native)]:
            for scale,y,p in [('slog',task['z'][u,ix],pred[u,ix]),('raw',task['y'][u,ix],raw[u,ix])]:
                row.update({f'{key}_{scale}_{scope}':v for key,v in score(y,p).items()})
        rows.append(row)
        frames.append(pd.DataFrame(dict(group=task['group'],unit=task['units'][u],location=task['location'],
             rep=rep,schedule=sch,method=method,row_id=task['row_id'][u,native],observed=task['y'][u,native],
             pred_slog=pred[u,native].astype(np.float64),pred_raw=raw[u,native],variance_slog=np.nan,
             is_common=np.isin(native,common))))
    return rows,frames

def infer_one(model, tasks, scaling, method, dest, batch_size=12):
    model.eval();rows=[];frames=[];audits=[]
    with torch.inference_mode():
        for task in tasks:
            entries=[(rep,sch) for rep in range(REPS) for sch in SCHEDULES]
            pos=np.arange(task['m'])
            for start in range(0,len(entries),batch_size):
                chunk=entries[start:start+batch_size]
                parts=[make_input(task,task['contexts'][rep][sch],scaling,pos) for rep,sch in chunk]
                outputs=model(**tensor_batch(parts))['imputed'].numpy()
                for i,(rep,sch) in enumerate(chunk):
                    # Slice before selecting slots to retain [time,unit] order.
                    pred=task['prior']+(outputs[i,:task['n'],:][:,pos].T*scaling['std']+scaling['mean'])
                    rr,ff=native_frames(task,rep,sch,method,pred)
                    rows.extend(rr);frames.extend(ff)
            # Test truth perturbation must leave BOTH inputs and predictions identical.
            for sch in SCHEDULES:
                c=task['contexts'][0][sch]
                original=make_input(task,c,scaling,pos)
                pert=dict(task);pert['z']=task['z'].copy()
                for u in range(task['m']):
                    pert['z'][u,np.setdiff1d(np.arange(task['n']),c[u])]+=100
                changed=make_input(pert,c,scaling,pos)
                assert all(np.array_equal(original[k],changed[k]) for k in original)
                a=model(**tensor_batch([original]))['imputed']
                b=model(**tensor_batch([changed]))['imputed']
                err=float((a-b).abs().max());assert err==0
                audits.append(dict(group=task['group'],schedule=sch,method=method,
                                   max_query_label_perturbation_prediction_change=err))
            print(f'outer{task["location"]} {method}: evaluated {task["group"]}',flush=True)
    pd.DataFrame(rows).to_parquet(dest/method/'runs.parquet',index=False)
    pd.concat(frames,ignore_index=True).to_parquet(dest/method/'query_predictions.parquet',index=False)
    dump(dest/method/'label_perturbation_audit.json',audits)

def run_outer(outer, selected=None):
    start=time.time();dest=OUT/f'outer_{outer}';dest.mkdir(exist_ok=True)
    try:
        tr,te=load_tasks(outer);scaling=scaler(tr);assert scaling['std']>0
        stream=episodes(tr,outer)
        dump(dest/'scaler.json',scaling)
        dump(dest/'episodes.json',stream)
        dump(dest/'provenance.json',dict(outer=outer,train_locations=sorted({t['location'] for t in tr}),
            test_groups=[t['group'] for t in te],all_training_labels_exclude_outer=True,
            protocol_sha256=sha(OUT/'protocol.json'),inner_prior_sha256=sha(PRIOR/f'outer_{outer}/inner_oof_predictions.parquet'),
            episode_sha256=sha(dest/'episodes.json'),support_manifest_sha256=sha(BASE/'contexts.parquet')))
        for method in (selected or METHODS):
            model=train_one(method,outer,tr,scaling,stream,dest)
            inference_done=dest/method/'inference_completed.json'
            if inference_done.exists():
                saved=json.loads(inference_done.read_text(encoding='utf-8'))
                assert saved['state_sha256']==sha(dest/method/'model.pt')
                for f,h in saved['files'].items():assert sha(dest/method/f)==h
                continue
            infer_one(model,te,scaling,method,dest)
            dump(inference_done,dict(state_sha256=sha(dest/method/'model.pt'),
                files={f:sha(dest/method/f) for f in ['runs.parquet','query_predictions.parquet','label_perturbation_audit.json']}))
        if selected is None:
            R=pd.concat([pd.read_parquet(dest/m/'runs.parquet') for m in METHODS],ignore_index=True)
            Q=pd.concat([pd.read_parquet(dest/m/'query_predictions.parquet') for m in METHODS],ignore_index=True)
            R.to_parquet(dest/'runs.parquet',index=False);Q.to_parquet(dest/'query_predictions.parquet',index=False)
            dump(dest/'completed.json',dict(outer=outer,seconds=time.time()-start,methods=METHODS,
                  files={f:sha(dest/f) for f in ['runs.parquet','query_predictions.parquet']}))
        return dict(outer=outer,status='PASS',seconds=time.time()-start)
    except Exception:
        err=traceback.format_exc();(dest/'error.txt').write_text(err,encoding='utf-8')
        print(err,flush=True)
        return dict(outer=outer,status='FAILED',error=err)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--workers',type=int,default=2)
    p.add_argument('--locations',type=int,nargs='+');p.add_argument('--methods',nargs='+',choices=METHODS)
    a=p.parse_args();prepare()
    dump(OUT/'environment_training.json',dict(python=sys.version,platform=platform.platform(),
         torch=torch.__version__,cuda=torch.cuda.is_available(),threads=torch.get_num_threads(),
         numpy=np.__version__,pandas=pd.__version__))
    if a.run:
        locs=a.locations or LOCATIONS
        if a.workers==1:
            reports=[run_outer(l,a.methods) for l in locs]
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
                reports=list(pool.map(run_outer,locs))
        dump(OUT/'run_reports.json',reports)
        assert all(r['status']=='PASS' for r in reports)

if __name__=='__main__': main()
