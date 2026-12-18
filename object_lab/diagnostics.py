"""Secondary checks after observing floor violations in the frozen predictions."""
import argparse
from pathlib import Path
import numpy as np

from pose_lab.audit import read
from pose_lab.score import project, metrics, window
from unified_lab.shapes import offsets, catalog
from .planner import load_models
from .model import identify, pack, forecast
from .score import save


def paired(a,b):
    gain = np.asarray(a)-np.asarray(b)
    draws = np.random.default_rng(18117).choice(gain,(10000,len(gain)),replace=True).mean(1)
    return dict(mean=float(gain.mean()),ci95=np.percentile(draws,[2.5,97.5]).tolist(),
                better=int((gain>0).sum()),worlds=len(gain))


def diagnostics(root):
    w = load_models(root/'model/weights.npz')
    out = dict(seed=18117,draws=10000)
    for key in ('test3','test5','long8'):
        methods = read(root/f'scores/{key}.json')['methods']
        d = pack(root/'data',key)
        layout = tuple(offsets(catalog()[i]) for i in d['ids'][0])
        with np.load(root/f'data/{key}.npz') as a:
            initial,f,pair,truth = a['state0'],a['force'],a['pair'],a['state'][:,12::12,:,:7]
        z = identify(d['p'],w,len(layout))
        raw = forecast(initial,f,layout,w,z)[0]
        repaired = project(raw,layout)
        np.testing.assert_array_equal(raw[...,3:],repaired[...,3:])
        capped = metrics(repaired,truth,window(pair),window(pair,True),layout)
        effects = {k:paired(methods[k]['xyz_mm']['per_world'],methods['full']['xyz_mm']['per_world'])
                   for k in ('blind','no_messages','shuffled')}
        out[key] = dict(raw_minus_projected_mm=paired(methods['full']['xyz_mm']['per_world'],
                                                     capped['xyz_mm']['per_world']),
                        intervention_minus_full_mm=effects,projected=capped)
    v = read(root/'scores/vision.json')['methods']
    out['vision'] = {k:paired(v['hold_5hz'][k]['per_world'],v['inertial_5hz'][k]['per_world'])
                     for k in ('xyz_mm','angle_deg')}
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    args = p.parse_args()
    save(args.root/'scores/diagnostics.json',diagnostics(args.root))
