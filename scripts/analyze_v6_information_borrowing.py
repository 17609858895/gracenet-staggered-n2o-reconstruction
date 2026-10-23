"""Inference-only explanation of the frozen cross-unit GP, representative rep 0.

The exact frozen contexts, outer-location parameters, HGB priors and common
queries are reused. No parameter estimation, residual filtering or refitting.
"""
from __future__ import annotations
import os
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '2'
import hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.linalg import cho_factor, cho_solve
from benchmark_cross_unit_design import covariance, make_tasks

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/cross_unit_design_20261017_r2'
OUT = ROOT / 'results/v6_figure_extensions_20261018/information_borrowing'
SCHEDULES = ['sync', 'stagger20', 'stagger']

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    input_paths = [SOURCE / 'data.parquet', SOURCE / 'contexts.parquet', SOURCE / 'protocol.json',
                   ROOT / 'scripts/benchmark_cross_unit_design.py']
    data = pd.read_parquet(input_paths[0])
    ctx = pd.read_parquet(input_paths[1]); ctx = ctx[ctx.rep.eq(0)]
    locations = sorted(map(int, data.location_group.unique()))
    for loc in locations:
        input_paths += [SOURCE / f'outer_{loc}/JointGP_parameters.json',
                        SOURCE / f'outer_{loc}/query_predictions.parquet']
    before = {str(p.relative_to(ROOT)): sha(p) for p in input_paths}
    component_rows, node_frames, checks = [], [], []
    for loc in locations:
        p = json.loads((SOURCE / f'outer_{loc}/JointGP_parameters.json').read_text(encoding='utf-8'))
        total = sum(p[key] ** 2 for key in ['shared', 'private', 'intercept', 'noise'])
        for key in ['shared', 'private', 'intercept', 'noise']:
            component_rows.append(dict(location=loc, component=key, amplitude=p[key], variance=p[key] ** 2,
                                       variance_fraction=p[key] ** 2 / total,
                                       ell_shared=p['ell_shared'], ell_private=p['ell_private']))
        saved = pd.read_parquet(SOURCE / f'outer_{loc}/query_predictions.parquet')
        saved = saved[saved.rep.eq(0) & saved.is_common & saved.method.isin(['JointGP', 'JointNoBorrow'])]
        lookup = saved.set_index(['group', 'unit', 'schedule', 'method', 'row_id'])
        assert lookup.index.is_unique
        for task in make_tasks(data[data.location_group.eq(loc)], 'outer_prior'):
            m, n = task['m'], task['n']
            gctx = ctx[ctx.group.eq(task['group'])]
            cs = {}
            for schedule in SCHEDULES:
                a = gctx[gctx.schedule.eq(schedule)].sort_values(['u', 'j'])
                assert len(a) == m * 10
                c = a.j.to_numpy().reshape(m, 10)
                assert np.array_equal(a.u.to_numpy(), np.repeat(np.arange(m), 10))
                assert np.array_equal(a.row_id.to_numpy().reshape(m, 10),
                                      np.take_along_axis(task['row_id'], c, axis=1))
                cs[schedule] = c
            common = [np.setdiff1d(np.arange(n), np.unique(np.concatenate([cs[s][u] for s in SCHEDULES])))
                      for u in range(m)]
            t = np.tile(task['time'], m); u = np.repeat(np.arange(m), n)
            mu = p['offset'] + p['slope'] * task['prior'].ravel()
            for schedule, c in cs.items():
                s = (c + np.arange(m)[:, None] * n).ravel()
                qi = np.concatenate([common[i] + i * n for i in range(m)])
                ks = covariance(t[s], u[s], t[s], u[s], p) + (p['noise'] ** 2 + 1e-6) * np.eye(len(s))
                ch = cho_factor(ks, lower=True)
                residual = task['z'].ravel()[s] - mu[s]
                alpha = cho_solve(ch, residual)
                cross = covariance(t[qi], u[qi], t[s], u[s], p)
                sp = dict(p, private=0., intercept=0.)
                shared_k = covariance(t[qi], u[qi], t[s], u[s], sp)
                private_k = cross - shared_k
                shared = shared_k @ alpha; private = private_k @ alpha
                reconstructed = mu[qi] + shared + private
                # This is the linear posterior coefficient multiplying support residuals.
                weight = cho_solve(ch, cross.T).T
                other = u[qi, None] != u[None, s]
                mass = np.sum(np.abs(weight) * other, axis=1) / np.sum(np.abs(weight), axis=1)
                own_gap = np.min(np.where(~other, np.abs(t[qi, None] - t[None, s]), np.inf), axis=1)
                other_gap = np.min(np.where(other, np.abs(t[qi, None] - t[None, s]), np.inf), axis=1)
                rows = []
                for k, ix in enumerate(qi):
                    uu, jj = divmod(int(ix), n)
                    key = (task['group'], task['units'][uu], schedule, 'JointGP', int(task['row_id'][uu, jj]))
                    frozen = lookup.loc[key]
                    no_borrow = lookup.loc[key[:3] + ('JointNoBorrow',) + key[4:]]
                    assert np.isclose(frozen.observed, task['y'][uu, jj], rtol=0, atol=1e-12)
                    rows.append(dict(group=task['group'], unit=task['units'][uu], location=loc, rep=0,
                        schedule=schedule, row_id=int(task['row_id'][uu, jj]),
                        prior_mean_slog=mu[ix], shared_correction_slog=shared[k], private_correction_slog=private[k],
                        reconstructed_slog=reconstructed[k], saved_joint_slog=frozen.pred_slog,
                        abs_shared_correction_slog=abs(shared[k]), abs_private_correction_slog=abs(private[k]),
                        cross_unit_abs_weight_fraction=mass[k], own_support_gap_days=own_gap[k],
                        other_support_gap_days=other_gap[k], support_gap_reduction_days=own_gap[k]-other_gap[k],
                        abs_error_joint_slog=abs(task['z'][uu, jj]-frozen.pred_slog),
                        abs_error_no_borrow_slog=abs(task['z'][uu, jj]-no_borrow.pred_slog)))
                frame = pd.DataFrame(rows)
                max_error = float(np.max(np.abs(frame.reconstructed_slog-frame.saved_joint_slog)))
                assert max_error < 1e-10, (loc, task['group'], schedule, max_error)
                checks.append(dict(location=loc, group=task['group'], schedule=schedule, queries=len(frame),
                                   maximum_slog_recomposition_error=max_error))
                node_frames.append(frame)
            print(f'Explained L{loc}: {task["group"]}', flush=True)
    nodes = pd.concat(node_frames, ignore_index=True)
    assert not nodes.duplicated(['unit', 'schedule', 'row_id']).any()
    assert nodes.groupby(['schedule']).size().nunique() == 1
    # Within each unit use query means for MAE and median correction/coverage,
    # then equally weight units through the location median. No node-level CI.
    medcols = ['abs_shared_correction_slog', 'abs_private_correction_slog', 'cross_unit_abs_weight_fraction',
               'own_support_gap_days', 'other_support_gap_days', 'support_gap_reduction_days']
    unit = nodes.groupby(['location', 'unit', 'schedule'], as_index=False)[medcols].median()
    errors = nodes.groupby(['location', 'unit', 'schedule'], as_index=False)[['abs_error_joint_slog','abs_error_no_borrow_slog']].mean()
    unit = unit.merge(errors, on=['location', 'unit', 'schedule'], validate='one_to_one')
    unit['MAE_reduction_slog'] = unit.abs_error_no_borrow_slog-unit.abs_error_joint_slog
    locs = unit.groupby(['location', 'schedule'], as_index=False).median(numeric_only=True)
    count = unit.groupby(['location', 'schedule'], as_index=False).size().rename(columns={'size':'n_units'})
    locs = locs.merge(count, on=['location','schedule'], validate='one_to_one')
    nodes.to_parquet(OUT/'query_decomposition_rep0.parquet', index=False)
    unit.to_csv(OUT/'unit_summary_rep0.csv', index=False)
    locs.to_csv(OUT/'location_summary_rep0.csv', index=False)
    pd.DataFrame(component_rows).to_csv(OUT/'learned_variance_components.csv', index=False)
    pd.DataFrame(checks).to_csv(OUT/'prediction_recomposition_checks.csv', index=False)
    after = {str(p.relative_to(ROOT)): sha(p) for p in input_paths}
    assert before == after, 'Frozen input changed during explanation.'
    provenance = dict(protocol='Inference-only posterior decomposition; fixed representative rep=0 in all groups and all three schedules.',
        refitting=False, fixed_common_query=True, outer_locations=locations,
        groups=int(nodes.group.nunique()), units=int(nodes.unit.nunique()),
        query_count_per_schedule=nodes.groupby('schedule').size().to_dict(),
        maximum_slog_recomposition_error=float(max(x['maximum_slog_recomposition_error'] for x in checks)),
        input_sha256=before, source_sha256=sha(__file__),
        environment=dict(python=sys.version, platform=platform.platform(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
        outputs={p.name:sha(p) for p in OUT.iterdir() if p.suffix in ['.parquet','.csv']})
    (OUT/'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    full = locs[locs.schedule.eq('stagger')]
    text = f'''# GP information borrowing: inference-only descriptive analysis

## Methods text for the manuscript or Supplementary Methods

The existing outer-location GP parameters, nested HGB priors, observation contexts and common queries were frozen. We selected repeat 0 before computing these explanation plots and retained all 30 eligible site-years and 444 unit-years. For each schedule, the posterior signed-log mean was decomposed exactly into the transformed HGB mean and shared and private kernel corrections. The private term includes the unit-intercept kernel. Reconstructed means were compared with the saved JointGP predictions; the largest absolute discrepancy was {provenance['maximum_slog_recomposition_error']:.3g}. No model was fitted.

The reported marginal variance fractions are squared learned amplitudes normalized by shared, private, unit-intercept and observation-noise variances; they describe the trained model, not variance explained in held-out observations. The tiny numerical jitter was excluded from these fractions. For each query, the cross-unit absolute coefficient mass is the sum of absolute posterior coefficients on other units divided by the sum on all supports. Coefficients can be signed and these fractions are not causal variable importance or a unique allocation of predictive information. Own and other support gaps are the nearest absolute temporal distance to the selected supports of the target unit and other units, respectively. Positive gap reduction means another unit was sampled closer to the query date.

Absolute correction magnitudes, coefficient masses and gaps were first summarized by their median within each unit, then by the median across units within location. Unit MAEs were query means, and the difference between JointNoBorrow and JointGP unit MAEs was summarized by its location median. Location points are descriptive: no query-level confidence intervals, significance tests or fitted association line were used. The main performance evidence remains the existing 20-repeat evaluation; this fixed-repeat explanation does not replace it.

## Results and interpretation

Across the seven held-out locations under fully staggered sampling, the median location-level cross-unit absolute coefficient mass was {100*full.cross_unit_abs_weight_fraction.median():.1f}%, and the median own-minus-other support gap was {full.support_gap_reduction_days.median():.2f} days. Median location-level signed-log MAE reduction relative to the identical learned GP with cross-unit covariance disabled was {full.MAE_reduction_slog.median():.4f}; {int((full.MAE_reduction_slog>0).sum())}/7 location summaries were positive in repeat 0. These diagnostics show how the fitted predictor uses selected observations. They do not establish a causal crop/soil mechanism, a new GP algorithm or independent prospective validation.

## Figure panels

(a) Learned marginal variance fractions for the shared temporal kernel, private temporal kernel, unit intercept and observation noise in each outer-location training fold. (b) Median absolute shared and private posterior corrections by held-out location for fully staggered sampling. (c) Cross-unit absolute posterior coefficient mass by schedule; markers are location summaries and black bars are their median. (d) Fully staggered location-level signed-log MAE reduction relative to JointNoBorrow versus the temporal support gap reduction; labels identify locations.
'''
    (OUT/'methods_and_interpretation.md').write_text(text, encoding='utf-8')
    print(json.dumps({k:v for k,v in provenance.items() if k not in ['input_sha256','environment','outputs']}, indent=2), flush=True)

if __name__ == '__main__':
    main()
