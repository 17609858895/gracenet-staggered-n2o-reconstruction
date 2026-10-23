"""Trainable node-grid event-GP pilot with strictly nested held-location priors.

Run: python scripts/benchmark_learned_event_gp.py --run --workers 2
     python scripts/benchmark_learned_event_gp.py --summarize

Four primary fixed ablations: learned stationary/event Matérn GP, each +/- query-window
raw-budget loss. A fifth prespecified event+budget variant adds raw daily MSE.
Every outer-training prior is three-group location-inner-OOF;
outer query priors are the existing held-location HGB predictions. This is an
observed-node-grid pilot, not the daily-weather-grid method specified in v4.
"""
from __future__ import annotations

import os
for _thread_name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_thread_name] = "2"

import argparse
import concurrent.futures
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import time
import traceback
import warnings

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "benchmark20_20261017"
OUT = DATA / "learned_event_gp"
Y = "N2O gN/ha/d"
SEED, K, REPS = 20261017, 10, 20
STEPS, BATCH, LR, BUDGET_WEIGHT, RAW_WEIGHT = 80, 8, .03, 1., .1
JITTER = 1e-6
VARIANTS = {
    "stationary_nll": (False, False, False),
    "event_nll": (True, False, False),
    "stationary_budget": (False, True, False),
    "event_budget": (True, True, False),
    "event_budget_rawdaily": (True, True, True),
}
HGB_PARAMS = dict(max_iter=250, learning_rate=.05, max_leaf_nodes=15,
                  min_samples_leaf=80, l2_regularization=5, max_bins=127,
                  early_stopping=False, random_state=SEED)
torch.set_num_threads(2)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
torch.set_default_dtype(torch.float64)


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slog(y):
    return np.sign(y) * np.log1p(np.abs(y))


def inverse(z):
    return np.sign(z) * np.expm1(np.abs(z))


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    residual = y - p
    denominator = np.sum((y - y.mean()) ** 2)
    return dict(R2=float(1 - np.sum(residual ** 2) / denominator) if denominator > 0 else np.nan,
                RMSE=float(np.sqrt(np.mean(residual ** 2))), MAE=float(np.mean(np.abs(residual))))


def preprocessor(d, features):
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(d[c])]
    categorical = [c for c in features if c not in numeric]
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                                                keep_empty_features=True), StandardScaler()), numeric),
        ("category", make_pipeline(SimpleImputer(strategy="constant", fill_value="__unknown__"),
                                     OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ], sparse_threshold=0)


def data_inputs():
    d = pd.read_parquet(DATA / "data.parquet")
    cfg = json.loads((DATA / "protocol.json").read_text(encoding="utf-8"))
    contexts = pd.read_parquet(DATA / "context_manifest.parquet")
    dense = pd.read_csv(DATA / "dense_units.csv")
    prior = pd.read_parquet(DATA / "HistGradientBoosting" / "predictions.parquet")
    assert d.row_id.is_unique and prior.row_id.is_unique
    prior = prior.set_index("row_id").reindex(d.row_id)
    assert np.array_equal(prior.index.to_numpy(), d.row_id.to_numpy())
    assert np.allclose(prior[Y], d[Y]) and np.isfinite(prior.pred_slog).all()
    d["outer_prior"] = prior.pred_slog.to_numpy()
    assert contexts.k.eq(K).all() and contexts.groupby(["unit", "rep"]).size().eq(K).all()
    return d, cfg, contexts, dense


def protocol():
    return dict(seed=SEED, k=K, repetitions=REPS, steps=STEPS, batch=BATCH, learning_rate=LR,
                budget_weight=BUDGET_WEIGHT, raw_daily_weight=RAW_WEIGHT,
                variants={key:list(value) for key,value in VARIANTS.items()}, hgb_parameters=HGB_PARAMS,
                threads_per_worker=2, node_grid=True,
                training="Within each dense outer location, exclude ALL its rows. Remaining locations are deterministically assigned to 3 location groups. Fit HGB excluding each inner group and predict that group; GP training uses only these nested OOF priors and outer-training labels.",
                evaluation="Existing outer held-location HGB priors; all 20 shared k=10 contexts; query is every unvisited real observation. No outer label enters parameter fitting, scales, stopping, or variant choice.",
                mean="Global learned offset + bounded positive prior slope; Matérn-3/2 residual amplitude, noise and length; event variants learn 3 bounded nonnegative event speed coefficients.",
                events="Observed-node proxies: known recent nitrogen (14-d decay, dose cap 100), P3/30 capped [0,1], FT7/3 capped [0,1]. Missing event information maps to no encoded pulse, not verified event absence.",
                warp="Trapezoidal positive speed integration only along existing observed nodes, start tau=0; divide by duration-weighted mean speed. NOT the full daily-weather-grid v4 method.",
                loss="Exact support-conditioned query JOINT Gaussian NLL divided by query count, plus optional lambda=1 Huber of query-only original-scale budget mean error divided by outer-training unit integral(abs(flux)) + 0.1*median(training unit integral(abs(flux))).",
                fifth_variant="event_budget_rawdaily additionally optimizes fixed lambda_raw=0.1 times query raw inverse-location MSE / (training-task flux RMS + 0.1*median(training-task flux RMS))^2; no outer-data scale or weight selection.",
                prediction="Common inverse-slog conditional location for matched point metrics; Gaussian original-scale conditional mean also reported. Query budget expected-mean and inverse-location-point budgets are kept distinct; known supports inserted only for complete-window reconstruction.",
                scale_boundary="Budget normalization is derived solely from outer-training units; no target outer flux informs a train-time scale.",
                data_sha256=digest(DATA / "data.parquet"), context_sha256=digest(DATA / "context_manifest.parquet"),
                outer_prior_sha256=digest(DATA / "HistGradientBoosting" / "predictions.parquet"),
                source_sha256=digest(Path(__file__)), python=platform.python_version(),
                versions={p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "torch"]})


def nested_priors(outer, d, cfg, dest, run_signature):
    cache = dest / "inner_oof_predictions.parquet"
    marker = dest / "inner_prior_provenance.json"
    training = d[d.location_group.ne(outer)].copy()
    if cache.exists() and marker.exists():
        meta = json.loads(marker.read_text(encoding="utf-8"))
        assert meta["run_signature"] == run_signature
        cached = pd.read_parquet(cache).set_index("row_id").reindex(training.row_id)
        assert np.isfinite(cached.inner_prior).all()
        training["inner_prior"] = cached.inner_prior.to_numpy()
        return training
    locations = sorted(int(x) for x in training.location_group.unique())
    assignment = {loc: j % 3 for j, loc in enumerate(locations)}
    p = np.full(len(training), np.nan)
    groups = training.location_group.map(assignment).to_numpy()
    fitlog = []
    for group in range(3):
        start = time.time()
        tr, va = groups != group, groups == group
        assert not training.loc[tr, "location_group"].eq(outer).any()
        train_locs = sorted(int(x) for x in training.loc[tr, "location_group"].unique())
        valid_locs = sorted(int(x) for x in training.loc[va, "location_group"].unique())
        assert not set(train_locs) & set(valid_locs)
        pre = preprocessor(training.loc[tr], cfg["features"])
        with threadpool_limits(limits=2):
            xt = pre.fit_transform(training.loc[tr, cfg["features"]])
            xv = pre.transform(training.loc[va, cfg["features"]])
            estimator = HistGradientBoostingRegressor(**HGB_PARAMS)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                estimator.fit(xt, slog(training.loc[tr, Y].to_numpy()))
                p[va] = estimator.predict(xv)
        fitlog.append(dict(inner_group=group, train_locations=train_locs, validation_locations=valid_locs,
                           outer_excluded=int(outer), train_n=int(tr.sum()), validation_n=int(va.sum()),
                           seconds=time.time()-start,
                           warnings=[dict(category=w.category.__name__, message=str(w.message)) for w in caught]))
        print(f"outer {outer} nested prior group {group} done ({time.time()-start:.1f}s)", flush=True)
    assert np.isfinite(p).all()
    training["inner_prior"] = p
    saved = training[["row_id", "unit", "location_group", Y]].copy()
    saved["inner_group"] = groups
    saved["inner_prior"] = p
    saved.to_parquet(cache, index=False)
    dump(marker, dict(run_signature=run_signature, outer=int(outer), assignment=assignment, fits=fitlog,
                      disjoint_location_assertions_passed=True, labels_used="outer-training only"))
    return training


def trapezoid_weights(t):
    t = np.asarray(t, float)
    dt = np.diff(t)
    assert np.all(dt > 0)
    w = np.zeros(len(t))
    w[:-1] += dt / 2
    w[1:] += dt / 2
    return w


def event_proxies(g):
    known = g.has_known_N_history.fillna(False).to_numpy(bool)
    day = g.days_since_N.to_numpy(float)
    dose = g.last_N.to_numpy(float)
    valid = known & np.isfinite(day) & np.isfinite(dose) & (day >= 0)
    nitrogen = np.zeros(len(g))
    nitrogen[valid] = np.exp(-np.minimum(day[valid], 365) / 14) * np.clip(dose[valid] / 100, 0, 1)
    rain = np.clip(g.P3.fillna(0).to_numpy(float) / 30, 0, 1)
    freeze = np.clip(g.FT7.fillna(0).to_numpy(float) / 3, 0, 1)
    return np.column_stack([nitrogen, rain, freeze])


def make_tasks(d, contexts, dense, prior_column):
    lookup = contexts.groupby(["unit", "rep"]).row_id.apply(list).to_dict()
    tasks = []
    for unit, g in d[d.unit.isin(dense.unit)].groupby("unit", sort=True):
        g = g.sort_values("Date")
        ids = g.row_id.to_numpy()
        n = len(g)
        t = (g.Date - g.Date.min()).dt.days.to_numpy(float)
        y = g[Y].to_numpy(float)
        w = trapezoid_weights(t)
        mapper = {int(v): j for j, v in enumerate(ids)}
        contexts_ix = [np.asarray([mapper[v] for v in lookup[(unit, rep)]], int) for rep in range(REPS)]
        for support in contexts_ix:
            assert len(np.unique(support)) == K and np.all(np.diff(support) > 0)
        task = dict(unit=unit, location=int(g.location_group.iloc[0]), row_id=ids, n=n,
                    y_np=y, t_np=t, w_np=w, abs_integral=float(w @ np.abs(y)),
                    flux_rms=float(np.sqrt(np.mean(y**2))), reference_budget=float(w @ y),
                    contexts=contexts_ix,
                    t=torch.tensor(t), w=torch.tensor(w), y=torch.tensor(y), z=torch.tensor(slog(y)),
                    prior=torch.tensor(g[prior_column].to_numpy(float)), events=torch.tensor(event_proxies(g)))
        tasks.append(task)
    return tasks


class LearnedGP(torch.nn.Module):
    def __init__(self, event=False):
        super().__init__()
        self.event = event
        self.offset = torch.nn.Parameter(torch.tensor(0.))
        self.slope = torch.nn.Parameter(torch.tensor(float(logit((1-.1)/1.9))))
        self.amplitude = torch.nn.Parameter(torch.tensor(float(logit((.6-.05)/3.95))))
        self.noise = torch.nn.Parameter(torch.tensor(float(logit((.6-.05)/1.95))))
        self.length = torch.nn.Parameter(torch.tensor(float(logit((30-1)/179))))
        self.event_speed = torch.nn.Parameter(torch.full((3,), float(logit(.25/3))), requires_grad=event)

    def parameters_physical(self):
        return dict(offset=2*torch.tanh(self.offset), slope=.1+1.9*torch.sigmoid(self.slope),
                    amplitude=.05+3.95*torch.sigmoid(self.amplitude),
                    noise=.05+1.95*torch.sigmoid(self.noise),
                    length=1+179*torch.sigmoid(self.length),
                    event_speed=3*torch.sigmoid(self.event_speed) if self.event else torch.zeros(3))

    def conditional(self, task, support, need_nll=True):
        par = self.parameters_physical()
        t, z = task["t"], task["z"]
        mu = par["offset"] + par["slope"] * task["prior"]
        if self.event:
            speed = 1 + task["events"] @ par["event_speed"]
            increment = torch.diff(t) * (speed[1:] + speed[:-1]) / 2
            mean_speed = increment.sum() / (t[-1] - t[0])
            tau = torch.cat([torch.zeros(1), torch.cumsum(increment, 0)]) / mean_speed
        else:
            tau = t
        distance = torch.abs(tau[:, None] - tau[None, :]) / par["length"]
        root = math.sqrt(3) * distance
        covariance = par["amplitude"] ** 2 * (1+root) * torch.exp(-root)
        s = torch.tensor(support, dtype=torch.long)
        mask = torch.ones(task["n"], dtype=torch.bool)
        mask[s] = False
        q = torch.arange(task["n"])[mask]
        cross = covariance[q][:, s]
        support_cov = covariance[s][:, s] + (par["noise"]**2 + JITTER) * torch.eye(len(s))
        chol = torch.linalg.cholesky(support_cov)
        mean = mu[q] + cross @ torch.cholesky_solve((z[s]-mu[s])[:, None], chol).squeeze(1)
        solved = torch.cholesky_solve(cross.T, chol)
        latent = covariance[q][:, q] - cross @ solved
        predictive = (latent + latent.T)/2 + (par["noise"]**2 + JITTER) * torch.eye(len(q))
        variance = torch.diag(predictive)
        assert bool((variance > 0).all())
        if need_nll:
            qchol = torch.linalg.cholesky(predictive)
            difference = z[q]-mean
            nll = (.5 * (difference @ torch.cholesky_solve(difference[:, None], qchol).squeeze(1))
                   + torch.log(torch.diag(qchol)).sum() + .5*len(q)*math.log(2*math.pi)) / len(q)
        else:
            nll = None
        return mean, variance, q, nll


def normal_raw_mean(mean, variance):
    """Exact E[sign(Z)(exp(abs(Z))-1)] for a Gaussian; y0=1."""
    std = torch.sqrt(variance)
    positive = torch.exp(mean + variance/2 + torch.special.log_ndtr((mean+variance)/std))
    negative = torch.exp(-mean + variance/2 + torch.special.log_ndtr((-mean+variance)/std))
    return positive - negative + torch.special.ndtr(-mean/std) - torch.special.ndtr(mean/std)


def train_variant(name, train_tasks, scale_floor, raw_floor, dest, outer):
    event, budget, raw_daily = VARIANTS[name]
    torch.manual_seed(SEED)
    model = LearnedGP(event=event)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    # The identical pre-generated meta-task schedule is used by all four variants.
    rng = np.random.default_rng(SEED + int(outer))
    locations = sorted(set(task["location"] for task in train_tasks))
    by_location = {loc: [j for j, task in enumerate(train_tasks) if task["location"] == loc] for loc in locations}
    schedule = []
    for step in range(STEPS):
        batch = []
        for _ in range(BATCH):
            loc = int(rng.choice(locations))
            batch.append((int(rng.choice(by_location[loc])), int(rng.integers(REPS))))
        schedule.append(batch)
    history = []
    for step, batch in enumerate(schedule):
        optimizer.zero_grad()
        losses, nlls, budgets, raw_losses = [], [], [], []
        for ti, rep in batch:
            task = train_tasks[ti]
            mean, variance, q, nll = model.conditional(task, task["contexts"][rep])
            predicted_query_budget = task["w"][q] @ normal_raw_mean(mean, variance)
            observed_query_budget = task["w"][q] @ task["y"][q]
            scale = task["abs_integral"] + scale_floor
            budget_loss = torch.nn.functional.huber_loss((predicted_query_budget-observed_query_budget)/scale,
                                                          torch.zeros(()), delta=1.)
            raw_point = torch.sign(mean)*torch.expm1(torch.abs(mean))
            raw_loss = ((raw_point-task["y"][q])/(task["flux_rms"]+raw_floor)).square().mean()
            nlls.append(nll)
            budgets.append(budget_loss)
            raw_losses.append(raw_loss)
            losses.append(nll + (BUDGET_WEIGHT*budget_loss if budget else 0.) + (RAW_WEIGHT*raw_loss if raw_daily else 0.))
        par = model.parameters_physical()
        regularizer = .001*(par["offset"]**2+(par["slope"]-1)**2)
        if event:
            regularizer = regularizer + .001*(par["event_speed"]/3).square().sum()
        loss = torch.stack(losses).mean() + regularizer
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"non-finite training loss, outer={outer}, variant={name}, step={step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        history.append(dict(step=step+1, loss=float(loss.detach()),
                            query_joint_nll=float(torch.stack(nlls).mean().detach()),
                            query_budget_huber=float(torch.stack(budgets).mean().detach()),
                            query_raw_normalized_mse=float(torch.stack(raw_losses).mean().detach())))
    pd.DataFrame(history).to_csv(dest / f"{name}_training.csv", index=False)
    torch.save(model.state_dict(), dest / f"{name}_state.pt")
    parameters = {key: value.detach().numpy().tolist() for key,value in model.parameters_physical().items()}
    dump(dest / f"{name}_parameters.json", dict(variant=name, parameters=parameters,
                                               fixed_steps=STEPS, last_training_loss=history[-1],
                                               scale_floor=scale_floor, raw_scale_floor=raw_floor))
    return model


def evaluate_variant(name, model, tasks):
    rows, query_frames = [], []
    model.eval()
    with torch.no_grad():
        for task in tasks:
            for rep, support in enumerate(task["contexts"]):
                mean, variance, q, _ = model.conditional(task, support, need_nll=False)
                q = q.numpy()
                mz, vz = mean.numpy(), variance.numpy()
                yp = inverse(mz)
                ym = normal_raw_mean(mean, variance).numpy()
                assert np.isfinite(yp).all() and np.isfinite(ym).all()
                observed = task["y_np"][q]
                completed_point = task["y_np"].copy()
                completed_mean = task["y_np"].copy()
                completed_point[q] = yp
                completed_mean[q] = ym
                bp = float(task["w_np"] @ completed_point)
                bm = float(task["w_np"] @ completed_mean)
                ref = task["reference_budget"]
                row = dict(model="NestedHGB", method=name, unit=task["unit"], location=task["location"], rep=rep, k=K,
                           n_evaluation=len(q), reference_budget=ref, pred_budget_point=bp, pred_budget_mean=bm)
                for suffix, truth, pred in [("slog", slog(observed), mz), ("raw", observed, yp), ("rawmean", observed, ym)]:
                    row.update({key+"_"+suffix: value for key,value in metrics(truth,pred).items()})
                for suffix,bvalue in [("point",bp),("mean",bm)]:
                    row[f"budget_AE_{suffix}"] = abs(bvalue-ref)
                    row[f"budget_bias_{suffix}"] = bvalue-ref
                    row[f"budget_APE_{suffix}"] = abs(bvalue-ref)/abs(ref)*100 if ref != 0 else np.nan
                rows.append(row)
                query_frames.append(pd.DataFrame(dict(method=name, unit=task["unit"], location=task["location"], rep=rep,
                                                       row_id=task["row_id"][q], observed=observed, pred_slog=mz,
                                                       variance_slog_observation=vz, pred_raw_point=yp, pred_raw_mean=ym)))
    return pd.DataFrame(rows), pd.concat(query_frames, ignore_index=True)


def run_outer(outer):
    dest = OUT / f"outer_{outer}"
    dest.mkdir(parents=True, exist_ok=True)
    config = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    done = dest / "completed.json"
    if done.exists():
        old = json.loads(done.read_text(encoding="utf-8"))
        assert old["run_signature"] == signature
        return outer, "cached"
    start = time.time()
    try:
        d, cfg, contexts, dense = data_inputs()
        train = nested_priors(outer, d, cfg, dest, signature)
        train_tasks = make_tasks(train, contexts, dense, "inner_prior")
        test_tasks = make_tasks(d[d.location_group.eq(outer)], contexts, dense, "outer_prior")
        assert train_tasks and test_tasks
        assert not any(t["location"] == outer for t in train_tasks)
        scale_floor = .1 * float(np.median([task["abs_integral"] for task in train_tasks]))
        raw_floor = .1 * float(np.median([task["flux_rms"] for task in train_tasks]))
        assert scale_floor > 0 and raw_floor > 0
        dump(dest / "task_and_scale_manifest.json", dict(outer=int(outer), train_units=len(train_tasks), test_units=len(test_tasks),
                  train_locations=sorted(set(t["location"] for t in train_tasks)),
                  scale_floor=scale_floor, training_integral_median=scale_floor/.1,
                  raw_scale_floor=raw_floor, training_flux_rms_median=raw_floor/.1,
                  all_training_priors_inner_oof=True, outer_labels_used_only_after_fitting=True))
        runs, queries = [], []
        for name in VARIANTS:
            t = time.time()
            model = train_variant(name, train_tasks, scale_floor, raw_floor, dest, outer)
            result, predictions = evaluate_variant(name, model, test_tasks)
            runs.append(result)
            queries.append(predictions)
            print(f"outer {outer} {name} trained and evaluated ({time.time()-t:.1f}s)", flush=True)
        pd.concat(runs, ignore_index=True).to_parquet(dest / "sparse_runs.parquet", index=False)
        pd.concat(queries, ignore_index=True).to_parquet(dest / "query_predictions.parquet", index=False)
        dump(done, dict(outer=int(outer), run_signature=signature, seconds=time.time()-start, variants=list(VARIANTS),
                        train_units=len(train_tasks), test_units=len(test_tasks), no_outer_parameter_fitting=True))
        return outer, "complete"
    except Exception:
        (dest / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        print(f"outer {outer} FAILED\n{traceback.format_exc()}", flush=True)
        return outer, "FAILED"


def paired_boot(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(paired_median=np.nan, ci_lo=np.nan, ci_hi=np.nan, improved=0, n_locations=0)
    draws = np.random.default_rng(SEED).choice(values, size=(20000,len(values)))
    medians = np.median(draws, axis=1)
    return dict(paired_median=float(np.median(values)), ci_lo=float(np.quantile(medians,.025)),
                ci_hi=float(np.quantile(medians,.975)), improved=int((values>0).sum()), n_locations=len(values))


def summarize():
    d, cfg, contexts, dense = data_inputs()
    locations = sorted(int(x) for x in dense.location.unique())
    frames, missing = [], []
    for loc in locations:
        path = OUT / f"outer_{loc}" / "sparse_runs.parquet"
        if path.exists() and (path.parent / "completed.json").exists():
            frames.append(pd.read_parquet(path))
        else:
            missing.append(loc)
    dump(OUT / "incomplete_outer_locations.json", missing)
    if missing:
        print("Incomplete outer locations:", missing, flush=True)
        return
    R = pd.concat(frames, ignore_index=True)
    columns = ["R2_slog","R2_raw","R2_rawmean","RMSE_raw","MAE_raw","MAE_slog",
               "budget_AE_point","budget_AE_mean","budget_APE_point","budget_APE_mean",
               "budget_bias_point","budget_bias_mean"]
    U = R.groupby(["method","location","unit"])[columns].median().reset_index()
    L = U.groupby(["method","location"])[columns].median().reset_index()
    U.to_csv(OUT / "unit_metrics.csv", index=False)
    L.to_csv(OUT / "location_metrics.csv", index=False)
    L.groupby("method")[columns].median().to_csv(OUT / "summary.csv")
    # Published comparisons use matched inverse-location point estimates. The
    # expected-mean budget is separately retained, not silently mixed with LIN.
    baseline = pd.read_parquet(DATA / "HistGradientBoosting" / "sparse_runs.parquet")
    baseline = baseline[baseline.method.isin(["ZERO","OFFSET","HYBRID","LIN","PCHIP"])].copy()
    baseline["budget_AE_point"] = abs(baseline.pred_budget-baseline.reference_budget)
    baseline["budget_APE_point"] = baseline.budget_APE
    B = baseline.groupby(["method","location","unit"])[["R2_slog","R2_raw","MAE_raw","budget_AE_point","budget_APE_point"]].median().reset_index()
    BL = B.groupby(["method","location"])[["R2_slog","R2_raw","MAE_raw","budget_AE_point","budget_APE_point"]].median().reset_index()
    combined = pd.concat([L, BL], ignore_index=True)
    paired = []
    comparisons = [(name,control) for name in VARIANTS for control in ["OFFSET","HYBRID","LIN","PCHIP"]]
    comparisons += [("event_nll","stationary_nll"),("event_budget","stationary_budget"),
                    ("stationary_budget","stationary_nll"),("event_budget","event_nll"),
                    ("event_budget_rawdaily","event_budget")]
    for name,control in comparisons:
        a = combined[combined.method.eq(name)].set_index("location")
        b = combined[combined.method.eq(control)].set_index("location")
        for metric in ["R2_slog","R2_raw","MAE_raw","budget_AE_point","budget_APE_point"]:
            diff = (a[metric]-b[metric])*(1 if metric.startswith("R2") else -1)
            paired.append(dict(method=name,control=control,metric=metric,**paired_boot(diff)))
    pd.DataFrame(paired).to_csv(OUT / "paired_location_contrasts.csv", index=False)
    combined.to_csv(OUT / "location_metrics_with_controls.csv", index=False)
    print(L.groupby("method")[columns].median().round(4).to_string(), flush=True)
    print("Saved 9-location trained event-GP pilot; all budget_AE summaries are hierarchical medians, NOT MAE.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--outer-locations", nargs="+", type=int)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    current = protocol()
    pfile = OUT / "protocol.json"
    if pfile.exists():
        saved = json.loads(pfile.read_text(encoding="utf-8"))
        assert saved == current, "Protocol/source/input changed; preserve the previous run and use a new output directory."
    else:
        dump(pfile, current)
    if args.run:
        locations = args.outer_locations or sorted(int(x) for x in pd.read_csv(DATA / "dense_units.csv").location.unique())
        if args.workers == 1:
            for loc in locations:
                print(run_outer(loc), flush=True)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
                for result in executor.map(run_outer, locations):
                    print(result, flush=True)
    if args.summarize:
        summarize()


if __name__ == "__main__":
    main()
