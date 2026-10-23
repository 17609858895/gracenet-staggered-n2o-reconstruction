"""Run the original conditional estimator on synthetic signals only."""
from pathlib import Path
import json, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from benchmark_cross_unit_design import contexts, predict, slog

def main():
    rng = np.random.default_rng(2801)
    m, n = 4, 40
    time = np.linspace(0, 180, n)
    signal = 0.6 * np.sin(time / 13) + 0.3 * np.cos(time / 30)
    z = signal[None, :] + np.arange(m)[:, None] * 0.15 + rng.normal(0, 0.04, (m, n))
    task = dict(m=m, n=n, time=time, z=z, prior=np.zeros((m, n)))
    p = json.loads((ROOT / 'results/cross_unit_design_20261017_r2/outer_1/JointGP_parameters.json').read_text())
    schedules = contexts(m, n, 'synthetic-example', 0)
    report = {'data': 'synthetic only', 'support_count_per_unit': 10, 'checks': {}}
    for schedule, support in schedules.items():
        assert support.shape == (m, 10)
        mean, variance = predict(task, support, p)
        perturbed = z.copy()
        for unit in range(m):
            perturbed[unit, np.setdiff1d(np.arange(n), support[unit])] += 1000
        other = dict(task, z=perturbed)
        mean2, _ = predict(other, support, p)
        assert np.array_equal(mean, mean2)
        report['checks'][schedule + '_unselected_label_invariance'] = True
        independent, _ = predict(task, support, p, no_borrow=True)
        changed_peers = z.copy()
        changed_peers[1:] += 10
        independent2, _ = predict(dict(task, z=changed_peers), support, p, no_borrow=True)
        assert np.array_equal(independent[0], independent2[0])
        assert np.isfinite(mean).all() and (variance > 0).all()
        report['checks'][schedule + '_no_borrowing_peer_invariance'] = True
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
