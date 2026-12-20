"""Score the two frozen, offline lever estimators on matched V72 four-push windows."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch
from fidelity_lab.native import Verifier
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from reach_lab.robot import V33_WEIGHTS
from terminal_lab import planner
from unified_lab.arm_score import _scan
from . import world,robot,footprint
from .score_rollout import project
from .score_protocol import roster


def collect(root,cache):
    for split in robot.FAMILIES:
        folder = root/'paired'/split
        layout = _scan(folder/'scan.npz',read(folder/'manifest.json')['scan_sha256'])[2]
        cells = footprint.shape(folder)
        for family,i in roster('paired'):
            if split!=family:
                continue
            name = folder/f'full-{i:03d}'
            with np.load(name.with_suffix('.npz'),allow_pickle=False) as z:
                u = z['actions'][1:]
                if len(u)!=4:
                    continue
                a = read(name.with_suffix('.json'))['plans'][1]
                h = a['horizon']
                body = h['finalists'][h['selected']]['body']
                obs,t = z['observed'],z['ticks']
                props = [a['estimated_friction'],a['estimated_mass'],
                         z['paddle'][t[0]:t[1]].sum(dtype=float)]
                guide = project(cache,layout,obs[1],obs[0],z['goal'],u,a['hypotheses'],*props,body)[0]
                yield (split,i),(obs[1],u,guide,props,cells,z['state'][t[2:],0,3:7],4)


@torch.inference_mode()
def audit(root,publish):
    out = root/'footprint_eval.json'
    if publish and out.exists():
        raise FileExistsError(out)
    nets = {}
    with np.load(footprint.PARAMS,allow_pickle=False) as z:
        for k in ('scanned','centerline'):
            net = footprint.Footprint().double()
            net.load_state_dict({name:torch.as_tensor(z[k+'.'+name]) for name in net.state_dict()})
            nets[k] = net.eval()
    cache = planner.load_models(robot.TERMINAL)[2]
    cache.update(world=world.load(),engine=Verifier(V33_WEIGHTS,workers=1))
    try:
        cases,rows = zip(*collect(root,cache))
    finally:
        cache['engine'].close()
    data = [torch.tensor(np.asarray(v),dtype=torch.double) for v in zip(*rows)]
    means = footprint.evaluate(data,nets)
    record = read(root/'rollout.json')['paired']['full']
    expected = tuple((c['split'],c['case']) for c in record['cases']
                     if any(len(w['steps'])==4 for w in c['windows']))
    if cases!=expected:
        raise ValueError('Different four-push test set')
    for j,step in enumerate(means,1):
        rotation = record['four_steps'][str(j)]['rotation_deg']
        for field,key in [('before','frozen'),('after','joint')]:
            np.testing.assert_allclose(step['mean_deg'][key],rotation[field],atol=.0001,rtol=0.)
    values = {k:footprint.distance(net(*data[:5],k=='scanned'),data[5])[:,-1].numpy() for k,net in nets.items()}
    delta = values['scanned']-values['centerline']
    draws = np.random.default_rng(70072).choice(delta,(10000,len(cases)),replace=True)
    result = dict(weights=digest(footprint.PARAMS),rollout=digest(root/'rollout.json'),steps=means,
                  delta_ci95=np.percentile(draws.mean(1),[2.5,97.5]).tolist(),
                  records=[dict(split=s,case=i,**{k:float(v[n]) for k,v in values.items()})
                           for n,(s,i) in enumerate(cases)])
    if publish:
        save(out,result)
    else:
        compare(result,read(out),'scanned contact evaluation')
    print(result['steps'][-1],result['delta_ci95'])


if __name__=='__main__':
    torch.set_num_threads(1)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
