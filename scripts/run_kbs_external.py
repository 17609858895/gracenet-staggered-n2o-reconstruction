"""Portable, no-refitting KBS reproduction using the original estimator."""
from pathlib import Path
import argparse, hashlib, json
import pandas as pd
import external_validation_20261021 as E

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    args = parser.parse_args()
    E.KBS = args.data.resolve(strict=True)
    out = Path(__file__).resolve().parents[1] / 'results/kbs_reproduction'
    out.mkdir(parents=True, exist_ok=True)
    pars = E.frozen_parameters()
    tasks = E.kbs_tasks()
    runs = E.evaluate(tasks, pars, 'KBS')
    sy, summary, contrasts = E.summarise(runs)
    runs.to_csv(out / 'runs.csv', index=False)
    sy.to_csv(out / 'site_year_metrics.csv', index=False)
    summary.to_csv(out / 'summary.csv', index=False)
    contrasts.to_csv(out / 'paired_contrasts.csv', index=False)
    subset_results = []
    for replicate in ['R1', 'R2', 'R3', 'R4']:
        subset = []
        for task in tasks:
            units = [u for u in task['units'] if u.endswith('_' + replicate)]
            if not units:
                # Public source uses simple replication strings in some exports.
                units = [u for u in task['units'] if u.rsplit('_', 1)[-1] == replicate[1:]]
            if len(units) != 4:
                raise ValueError(f'Expected four cropping systems for {replicate}: {units}')
            subset.append(dict(task, group=task['group'] + '|' + replicate,
                               units=units, obs={u: task['obs'][u] for u in units}))
        _, _, c = E.summarise(E.evaluate(subset, pars, f'KBS_{replicate}'))
        c['replicate_subset'] = replicate
        subset_results.append(c)
    pd.concat(subset_results, ignore_index=True).to_csv(out / 'posthoc_cross_treatment_contrasts.csv', index=False)
    (out / 'execution.json').write_text(json.dumps({'data_sha256': hashlib.sha256(E.KBS.read_bytes()).hexdigest(), 'refitting': False, 'years': len(tasks), 'parameter_folds': E.FOLDS, 'repetitions': E.REPS}, indent=2), encoding='utf-8')
    print(contrasts[['metric', 'contrast', 'median', 'ci_low', 'ci_high']].to_string(index=False))

if __name__ == '__main__':
    main()
