"""V55 chronological active contacts. The history belongs to one surface stream."""
import json

import numpy as np

from continual_lab.explore import Agent, MODEL, BUDGET
from discovery_lab.robot import schedule as checkpoints
from object_lab.observations import digest


ORDER = ('round1','round2','validation')


def schedule(block,split):
    from .robot import protocol,arm_layout
    modes,splits,generate = protocol(block)
    mode = 'test' if block=='validation' else 'explore'
    if block not in ORDER or split not in ('low','high') or tuple(modes)!=(mode,):
        raise ValueError('Unsupported acquisition protocol')
    layouts = generate(split)
    cells = [np.asarray(a).tolist() for a in arm_layout(split,block=block)]
    return dict(protocol='V55',block=block,split=split,mode=mode,hz=240,renders=6,
                seed=splits[split][0],tiles_xy_m=cells,stroke_budget=BUDGET,
                recordings=[f'{mode}-{i:03d}' for i in range(len(layouts))],
                checkpoints=checkpoints(split)['checkpoints'])


def resume(root,block,split):
    """Resume both the prior mean and the feature precision for information gain."""
    if split not in ('low','high') or block not in ORDER:
        raise ValueError('Invalid stream')
    agent = Agent()
    parent = None
    if block!='round1':
        prev = ORDER[ORDER.index(block)-1]
        folder = root/prev/split
        path = folder/'manifest.json'
        meta = json.loads(path.read_bytes())
        expected = schedule(prev,split)
        if (any(meta.get(k)!=v for k,v in expected.items()) or not meta.get('isaac')
                or meta['weights']!=digest(folder/'weights.npz')
                or meta['labels']!=digest(folder/'labels.json')):
            raise ValueError('Missing data or damaged previous snapshot')
        with np.load(folder/'weights.npz',allow_pickle=False) as z:
            if (z['precision'].shape!=agent.model.precision.shape or z['rhs'].shape!=agent.model.rhs.shape
                    or int(z['count'])!=meta['updates_after'] or int(z['count'])<1):
                raise ValueError('Invalid previous model')
            agent.model.precision[:] = z['precision']
            agent.model.rhs[:] = z['rhs']
            agent.model.count = int(z['count'])
            np.linalg.cholesky(agent.model.precision)
            np.testing.assert_allclose(agent.model.weights(),z['weights'],atol=1.e-10)
        parent = dict(block=prev,split=split,manifest=digest(path),weights=meta['weights'])
    if block=='validation':
        agent.model.freeze()
    return agent,parent
