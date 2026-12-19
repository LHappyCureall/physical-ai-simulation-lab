"""Archive open-loop trajectories without reading states beyond the initial condition."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from implicit_lab.predict import inputs
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read
from recursive_lab.pack import WEIGHTS
from spatial_lab.model import load
from coupled_lab.model import rollout

FREE = ('a29five','a29eight','a29confirm')
KEYS = (*FREE,'arm30test')
METHODS = ('v27','control','full')
V27 = Path(__file__).resolve().parents[1]/'reference/coupled/model/weights.npz'


def checkpoint(root,name):
    if name not in METHODS:
        raise ValueError(name)
    if name=='v27':
        return V27
    return root/('control' if name=='control' else 'model')/'weights.npz'


def source(root, key):
    return root/'confirm' if key == 'a29confirm' else root


def hashes(root,key,name):
    return dict(source=digest(source(root,key)/f'data/{key}.npz'),encoder=digest(WEIGHTS),
                weights=digest(checkpoint(root,name)))


@torch.no_grad()
def arm(root, weights, short):
    """Three-body paddle forecast. Only the independent probe informs identification."""
    from coupled_lab.engine import Engine
    from coupled_lab.model import diagnostics
    from object_lab.model import geometry, probe_features, response, identify
    from pose_lab.protocol import path
    from recursive_lab.model import inputs as initial_state, network, poses
    from unified_lab.shapes import offsets, catalog

    torch.set_num_threads(1)
    with np.load(root/'data/arm30test.npz', allow_pickle=False) as d:
        ids, s, cmd = d['ids'], d['state0'], d['cmd']
        if not np.all(ids == ids[:1]):
            raise ValueError('Mixed scene layouts')
        layout = [offsets(catalog()[i]) for i in ids[0]]
        pre = d['probe_state']
        geom = np.stack([geometry([a]) for a in layout])
        features = probe_features(pre[:, 0], d['probe_cmd'], np.stack([geom]*len(s)), [layout]*len(s))
        obs = response(pre[:, 0], pre[:, -1], d['probe_push'].sum((1, 2)))
    z = identify(np.column_stack((features, obs)), load(WEIGHTS), 3)
    state, shape = initial_state(s, layout, z)
    sim = Engine(3, 'cpu', torch.float64, hand=True)
    net = network(weights)
    force = torch.zeros_like(state[0])
    curve = torch.tensor(path(cmd[:, None], np.arange(61)[None]/60.), dtype=torch.float64)
    series, totals = [], torch.zeros(8, dtype=torch.double)
    ticks = 6 if short else 60
    for k in range(ticks):
        tool = curve[:, k], 60.*(curve[:, k+1]-curve[:, k])
        state, d = sim.step(state, force, shape, net, mode='adaptive', tool=tool, diagnostics=True)
        totals += diagnostics(d).sum(0)
        if (k+1)%6 == 0:
            series.append(poses(state[0].numpy(), state[1].numpy()))
    start, err, bad, points, multiple, outer, inner, loose = totals.tolist()
    steps = len(s)*ticks
    return np.stack(series, 1), dict(steps=steps, refined=0, solves=steps, unconverged=int(bad),
        pair_points=int(points), multi_pairs=int(multiple), residual_mean=err/steps,
        initial_mean=start/steps, outer=int(outer), inner=int(inner), loose=int(loose))


def run(root,key,name,device,short=False):
    w = load(checkpoint(root,name))
    if key == 'arm30test':
        pred, info = arm(root,w,short)
    elif key in FREE:
        s,f,layout,_,z = inputs(source(root,key),key)
        pred,info = rollout(s,f[:,:12] if short else f,layout,w,z,'adaptive',stats=True,device=device)
    else:
        raise ValueError(key)
    return pred.astype('f'),info


def generate(root,key,name,device):
    if key == 'arm30test':
        device = 'cpu'
    path = root/'predictions'/f'{key}_{name}.npz'
    path.parent.mkdir(exist_ok=True)
    pred,info = run(root,key,name,device)
    np.savez_compressed(path,poses=pred)
    save(path.with_suffix('.json'),dict(method=name,split=key,hz=10,stats=info,device=device,
         torch=str(torch.__version__),inputs=hashes(root,key,name),sha256=digest(path)))
    print(key,name,pred.shape,info,flush=True)


def archived(root,key,name,shape):
    path = root/'predictions'/f'{key}_{name}.npz'
    row = read(path.with_suffix('.json'))
    if (row['sha256']!=digest(path) or row['inputs']!=hashes(root,key,name)
            or row['method']!=name or row['split']!=key or row['hz']!=10):
        raise ValueError('Forecast or source changed')
    with np.load(path) as f:
        pred = f['poses'].astype('d')
    if pred.shape!=shape or not np.isfinite(pred).all():
        raise ValueError('Invalid pose archive')
    np.testing.assert_allclose(np.linalg.norm(pred[...,3:],axis=-1),1.,atol=2.e-5)
    info = row['stats']
    if (info['solves']!=shape[0]*shape[1]*6 or info['steps']!=info['solves']
            or not 0<=info['outer']<=5*info['solves']
            or not info['outer']<=info['inner']<=6*info['outer']
            or not 0<=info['unconverged']<=info['loose']<=info['solves']):
        raise ValueError('Invalid iteration counts')
    return pred,row


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    cli.add_argument('--keys',choices=KEYS,nargs='+',default=KEYS)
    cli.add_argument('--methods',choices=METHODS,nargs='+',default=METHODS)
    args = cli.parse_args()
    for key in args.keys:
        for name in args.methods:
            generate(args.root,key,name,args.device)
