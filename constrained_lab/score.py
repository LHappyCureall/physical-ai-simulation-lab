"""Reproduce locked dynamics, ported checkpoint, RGB-D, numerical and policy comparisons."""
import argparse
from pathlib import Path
import numpy as np
from object_lab.check import validate
from object_lab.score import errors, graph_metrics, summary, save
from object_lab.model import pack, identify, forecast as legacy, push as old_push
from object_lab.diagnostics import paired
from pose_lab.score import distance, metrics, window
from unified_lab.shapes import offsets, catalog
from . import arm_score, vision, numerics
from .model import forecast, push, load
from .overlap import measure


def dynamics(root,key):
    src = root/'data'
    w = load(root/'model/weights.npz')
    control = load(root/'control/weights.npz')
    parent = load(Path(__file__).resolve().parents[1]/'reference/objects/model/weights.npz')
    checked = validate(src,key)
    arm = key.startswith('arm')
    d = pack(src,key)
    with np.load(src/f'{key}.npz') as a:
        s,f,truth,pair,cmd,props = (a['state0'],a['force'],a['state'][:,12::12,:,:7],
                                   a['pair'],a['cmd'],a['props'])
    layout = tuple(offsets(catalog()[j]) for j in d['ids'][0])
    z = identify(d['p'],w,len(layout))
    first,repeat = window(pair),window(pair,True)
    result = dict(capture=checked,post_worlds=len(first[0]),repeat_worlds=len(repeat[0]),
                  identification=summary(z,props,arm),measured_overlap=measure(truth,layout),methods={})
    def record(name,p):
        stats = metrics(p,truth,first,repeat,layout)
        if arm:
            xyz,deg = distance(p[:,-1,0],truth[:,-1,0])
            stats.update(target_mm=float(xyz.mean()),target_deg=float(deg.mean()))
        stats['pair_overlap'] = measure(p,layout)
        result['methods'][name] = stats

    p = (old_push(s[...,:7],cmd,layout,parent,z)[0] if arm else legacy(s,f,layout,parent,z)[0])
    record('v18',p)
    for name,network,opts in [('control',control,dict(constrain=False)),('post_only',control,{}),
                              ('raw',w,dict(constrain=False)),('no_pairs',w,dict(pairs=False)),
                              ('no_jacobi',w,dict(precondition=False)),('no_probe',w,{}),('full',w,{})]:
        latent = np.zeros_like(z) if name=='no_probe' else z
        if arm:
            pred,extra = push(s[...,:7],cmd,layout,network,latent,endpoint=False,**opts)
        else:
            pred,extra = forecast(s,f,layout,network,latent,**opts)
        record(name,pred)
        if name=='full':
            xy = np.linalg.norm(pred[...,:2]-truth[...,:2],axis=-1)
            sd = extra['rms']
            result['uncertainty'] = errors(xy[:,-1,0],sd[:,-1,0]) if arm else errors(xy,sd)
            result['contact'] = graph_metrics(extra['prob'],d['hit'])
            result['stiffness'] = np.percentile(extra['k'],[5,50,95]).tolist()
            modes = extra['hypotheses']
            # This oracle knows the future. It tests diversity, never controls the robot.
            x = np.linalg.norm(modes[...,:3]-truth[:,:,None,:,:3],axis=-1)*1000.
            loss = x[:,-1,:,0] if arm else x.mean((1,3))
            result['diversity'] = dict(primary_mm=float(loss[:,0].mean()),
                                       oracle_mm=float(loss.min(1).mean()),
                                       wins=np.bincount(loss.argmin(1),minlength=3).tolist())
        del pred,extra
    methods = result['methods']
    result['gain_mm'] = {name:paired(row['xyz_mm']['per_world'],methods['full']['xyz_mm']['per_world'])
                         for name,row in methods.items() if name!='full'}
    return result


KEYS = ('c19five','c19eight','arm20test','numerics','vision','robot')


def evaluate(root,key):
    if key=='vision':
        w = load(root/'model/weights.npz')
        return vision.evaluate(root/'data',w,identify(pack(root/'data','c19five')['p'][:8],w,5))
    if key=='robot':
        return arm_score.evaluate_both(root/'robot',root/'model/weights.npz')
    if key=='numerics':
        return numerics.evaluate(root)
    return dynamics(root,key)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--keys',nargs='+',choices=KEYS,default=KEYS)
    args = cli.parse_args()
    for key in args.keys:
        save(args.root/f'scores/{key}.json',evaluate(args.root,key))
        print(key,'complete',flush=True)
