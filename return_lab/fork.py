"""V47 intervention schedule. Read frozen V46 training trajectories only."""
from argparse import ArgumentParser
import json

import numpy as np

from object_lab.observations import digest
from passage_lab import robot as v46, servo
from pose_lab.audit import read
from . import learn, learn_data


MODES = ('original', 'alternative')
ROOT = learn_data.ROOT/'paired'
SPLITS = ('low', 'high')
COMMAND_MIN_MM = 3.
LAYOUTS = 4


def source(split, case, suffix):
    return ROOT/split/f'full-{case:03d}.{suffix}'


def rate(index, step):
    controller = servo.select('full', index, step)
    return 0. if controller is None else 7.5 if controller is servo.Sparse else 15.


def freeze(plan, k, alternative=None):
    """Keep only the old first command, prediction and inputs for the V46 trigger."""
    if k == 0:
        if alternative is not None:
            raise ValueError('Cannot intervene on the probe')
        row = dict(commands=plan['commands'][:1], predicted=plan['predicted'][:1], source_finalist=None)
    else:
        h = plan['horizon']
        selected = h['selected'] if alternative is None else int(alternative)
        f = h['finalists'][selected]
        if not f['feasible'] or f['peak_mm'] > 20.:
            raise ValueError('Selected source branch failed the displacement screen')
        row = dict(commands=f['commands'][:1], predicted=f['path'][:1],
                   sigma_mm=f['sigma_mm'], source_finalist=selected,
                   horizon=dict(stage=h['stage'],body=f['body'],selected=0,
                                finalists=[dict(raw_peaks_mm=f['raw_peaks_mm'])]))
        if alternative is None and (row['commands'] != plan['commands'][:1]
                                    or row['predicted'] != plan['predicted'][:1]):
            raise ValueError('Selected source branch disagrees with the executed plan')
    row['requested_hz'] = rate(k,row)
    if alternative is None and row['requested_hz'] != plan['requested_hz']:
        raise ValueError('Source servo cadence mismatch')
    return row


def script(spec, mode):
    if mode not in MODES:
        raise ValueError('Unknown fork mode')
    plans = read(source(spec['split'],spec['case'],'json'))['plans']
    k = spec['push']-1
    branch = spec['finalist'] if mode == 'alternative' else None
    return [freeze(plans[j],j) for j in range(k)] + [freeze(plans[k],k,branch)]


def replay(observed, goal, remaining, sequence, inferred, mode, history):
    """Replay the commands. Actual observations drive the live within-push servo."""
    if mode not in MODES or not 1 <= remaining == len(sequence)-len(history):
        raise ValueError('Replay alignment error')
    return sequence[len(history)]


def propose(log, k, rows, model, archive):
    """Rank only alternatives present in training, on the same body and cadence."""
    if not len(rows):
        return None
    plan = log['plans'][k]
    h = plan['horizon']
    if h['body'] != 0:
        return None
    u = np.asarray(plan['commands'][0])
    choices = []
    for row in rows:
        j = int(archive['finalist'][row])
        alt = freeze(plan,k,j)
        gap = float(1000*np.linalg.norm(u[:4]-alt['commands'][0][:4]))
        if (gap < COMMAND_MIN_MM or alt['horizon']['body'] != 0 or
                alt['requested_hz'] != plan['requested_hz']):
            continue
        joint,short = learn.probabilities(model,archive['x'][row:row+1])[0]
        cost = 16.*(.5-joint)+8.*(short-.5)
        choices.append((float(cost),j,gap))
    if not choices:
        return None
    cost,j,gap = min(choices)
    return dict(finalist=j, original_finalist=int(h['selected']), predicted_cost_mm=cost,
                command_difference_mm=gap, hz=plan['requested_hz'])


def verify(spec, canonical, index):
    """Confirm actual failure and the pre-breach decision from 240 Hz source data."""
    split, case = spec['split'],spec['case']
    initial,goal,_ = canonical[case]
    commands = [s['commands'][0] for s in script(spec,'original')]
    for suffix in ('json','npz'):
        path = source(split,case,suffix)
        if digest(path) != index['sources'][path.relative_to(learn_data.ROOT).as_posix()]:
            raise ValueError('Source changed since V47 training')
    with np.load(source(split,case,'npz'),allow_pickle=False) as z:
        np.testing.assert_allclose(z['initial'],initial,rtol=0.,atol=1.e-7)
        np.testing.assert_allclose(z['goal'],goal,rtol=0.,atol=1.e-7)
        np.testing.assert_array_equal(z['actions'][:spec['push']],commands)
        xy = z['state'][:,:,:2].astype(float)
        offset = xy[-1,0]-goal
        axis = goal-xy[0,0]
        short = offset@axis/np.linalg.norm(axis) < -.010
        drift = np.linalg.norm(xy[:,1:]-xy[0,1:],axis=-1)
        stop = z['ticks'][spec['push']-1]
        if (drift[:stop+1].max() > .020 or short != spec['undershoot']
                or (drift.max() <= .020 and np.linalg.norm(offset) <= .010)):
            raise ValueError('Expected an eligible decision from a measured failure')


def select(split, model_path=learn.DEFAULT):
    if split not in SPLITS or digest(model_path) != digest(learn.DEFAULT):
        raise ValueError('Expected low/high and the frozen V47 checkpoint')
    model = learn.load(model_path)
    directory = learn.DEFAULT.parent
    index = read(directory/'records.json')
    with np.load(directory/'samples.npz',allow_pickle=False) as z:
        archive = {key:z[key] for key in ('x','episode','part','stroke','finalist')}
    parts = learn_data.partition('paired',split)
    canonical = v46.protocol('paired')[2](split)
    available = {}
    for i,record in enumerate(index['episodes']):
        if (record['part'] == 'train' and not record['success']
                and record['name'].startswith(f'paired/{split}/full-')):
            case = int(record['name'][-3:])
            if parts[case] != 0 or case in available:
                raise ValueError('Training identity conflict')
            available[case] = i
    selected,used = [],set()
    for k in (2,3):
        for short in (True,False):
            for case,i in sorted(available.items()):
                if case in used or index['episodes'][i]['undershoot'] != short:
                    continue
                rows = np.flatnonzero((archive['episode'] == i) & (archive['part'] == 0)
                                       & (archive['stroke'] == k) & (archive['finalist'] >= 0))
                if not len(rows):
                    continue
                log = read(source(split,case,'json'))
                choice = propose(log,k,rows,model,archive)
                if choice is None:
                    continue
                reverse = (len(selected)+(split == 'high'))%2
                order = MODES[::-1] if reverse else MODES
                spec = dict(split=split,case=case,push=k+1,undershoot=short,order=list(order),**choice)
                verify(spec,canonical,index)
                selected.append(spec)
                used.add(case)
                break
    if len(used) != LAYOUTS:
        raise ValueError('Could not fill the fixed design')
    return selected


def manifest(split, specs):
    return dict(split=split, protocol='V47-forks', renders=6, hz=240, specs=specs,
                recordings=[f"{m}-{r['case']:03d}" for r in specs for m in r['order']],
                training={f:digest(learn.DEFAULT.with_name(f))
                          for f in ('weights.npz','records.json','samples.npz')})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=SPLITS)
    args = parser.parse_args()
    for s in ([args.split] if args.split else SPLITS):
        print(json.dumps(select(s),indent=2,allow_nan=False))
