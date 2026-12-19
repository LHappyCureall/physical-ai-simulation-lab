"""Recompute V35 transfer scores from the original V34 executions on CPU."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import residual as model
from . import residual_train as train
from .residual_data import SETS, records


BOOTSTRAP = 10000
WEIGHTS = {'rollout': 'weights.npz', 'control': 'control.npz'}


def selection(trace, baseline):
    choices = [(baseline, 0, 0.)]
    if ([x['step'] for x in trace['history']] != list(range(100, train.STEPS+1, 100))
            or trace['steps'] != train.STEPS):
        raise ValueError('Incomplete V35 schedule')
    for entry in trace['history']:
        scores = np.array(entry['validation'])
        if (scores.shape != (len(model.GATES),) or not np.isfinite(scores).all()
                or np.min(scores) < 0 or abs(scores[0]-baseline) > 1.e-6
                or not np.isfinite(entry['loss']) or entry['loss'] < 0):
            raise ValueError('Invalid V35 validation row')
        choices.extend((val, entry['step'], gate) for val, gate in zip(scores, model.GATES))
    best, step, gate = min(choices)
    if (step != trace['selected'] or gate != trace['gate']
            or not np.isclose(best, trace['score'], atol=1.e-7, rtol=0.)):
        raise ValueError('Inconsistent V35 validation choice')


def paired(errors, groups):
    """Bootstrap whole layouts, including all historical controllers together."""
    sizes = {name: len(modes) for name, modes in SETS}
    counts = np.array([sizes[key.split('/')[0]] for key in groups])
    idx = np.repeat(np.arange(len(groups)), counts)
    rng = np.random.default_rng(train.SEED)
    draws = rng.integers(0, len(groups), size=(BOOTSTRAP, len(groups)))
    results = {}
    for name in ('native', 'control'):
        diff = errors[name]-errors['rollout']
        if len(diff) != len(idx):
            raise ValueError('Incomplete group score data')
        total = np.array([diff[idx == k].sum(axis=0) for k in range(len(groups))])
        means = total[draws].sum(axis=1)/counts[draws].sum(axis=1)[:, None, None]
        lower, upper = np.percentile(means, [2.5, 97.5], axis=0)
        results[name+'_minus_rollout'] = {
            horizon: {field: dict(mean=float(diff[:, i, k].mean()),
                                  ci95=[float(lower[i, k]), float(upper[i, k])])
                      for k, field in enumerate(train.METRICS)}
            for i, horizon in enumerate(train.HORIZONS)}
    return results


def evaluate(root, retrain=False):
    """Check training inputs and gates before opening the six test layouts."""
    root = Path(root)
    log = read(root/'train.json')
    if (log['seed'] != train.SEED or log['steps'] != train.STEPS or tuple(log['gates']) != model.GATES
            or set(log['history']) != set(WEIGHTS)):
        raise ValueError('Unexpected V35 run metadata')
    data, a = records('train')
    val, b = records('validation')
    compare(dict(train=a, validation=b), log['inputs'], 'records')
    if (len(a['groups']) != 24 or len(b['groups']) != 6 or a['episodes'] != 64 or b['episodes'] != 16
            or set(a['groups']).intersection(b['groups'])):
        raise ValueError('Invalid train and validation allocation')
    models = {}
    for name, file in WEIGHTS.items():
        trace = log['history'][name]
        control = name == 'control'
        path = root/file
        if trace['control'] != control or digest(path) != trace['weights_sha256']:
            raise ValueError(f'Expected selected {name} checkpoint')
        selection(trace, train.score(train.metrics(val, val[3])))
        w = models[name] = model.load(path)
        if (float(w['gate']) != trace['gate']
                or abs(train.validation(w, val)-trace['score']) > 1.e-6):
            raise ValueError('Incorrect V35 selected weights')
        if retrain:
            rerun, history = train.fit(data, val, control=control)
            compare(history, {k: v for k, v in trace.items() if k != 'weights_sha256'}, 'training')
            for k in model.SHAPES:
                np.testing.assert_allclose(rerun[k], w[k], atol=1.e-6, rtol=0.)
    compare(train.evaluate(data, models), log['training_scores'], 'train')
    compare(train.evaluate(val, models), log['validation_scores'], 'validation')
    test, c = records('test')
    if (len(c['groups']) != 6 or c['episodes'] != 16
            or len(set(a['groups']+b['groups']+c['groups'])) != 36):
        raise ValueError('Invalid test allocation')
    scores = train.evaluate(test, models)
    errors = {'native': train.metrics(test, test[3])}
    for name, w in models.items():
        errors[name] = train.metrics(test, train.forecast(w, test))
    return dict(train_sha256=digest(root/'train.json'), inputs=c,
                labels='PhysX endpoints for testing. Training and selection use RGB-D labels.',
                single='Mean of two individual post-probe pushes with pose and posterior refreshed.',
                recursive='Endpoint of both recorded pushes simulated from the probe endpoint. '
                          'No future observation or impulse. Both executed commands held fixed.',
                metrics='Mean Euclidean XY error in mm and absolute wrapped yaw error in degrees. '
                        'Neighbor averages the two non-target bodies. Drift is maximum neighbor '
                        'displacement from the observed RGB-D reset at the specified endpoint.',
                bootstrap='10,000 layout-cluster resamples with all controllers kept together. '
                          'Episode-weighted means. Descriptive intervals from only six layouts.',
                scores=scores, paired=paired(errors, c['groups']))


def audit(root, retrain=False):
    result = evaluate(root, retrain)
    compare(result, read(Path(root)/'test.json'), 'residual')
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--publish', action='store_true', help='Write the first test report in a new run')
    parser.add_argument('--retrain', action='store_true', help='Also replay both 2,400-update fits')
    args = parser.parse_args()
    if args.publish:
        dest = args.root/'test.json'
        if dest.exists():
            raise FileExistsError(dest)
        save(dest, evaluate(args.root, args.retrain))
    else:
        audit(args.root, args.retrain)
    print('Verified V35 residual training, validation and paired test scores')
