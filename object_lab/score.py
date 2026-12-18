"""Locked test splits, model interventions and replay of sensor-based decisions."""
from pathlib import Path
import argparse
import json
import numpy as np
from pose_lab.score import distance, metrics, window
from unified_lab.shapes import catalog, offsets
from . import arm_score, visual_score
from .check import validate
from .planner import load_models
from .model import push, forecast, identify, pack, WIDTH, CENTER
from .observations import digest


def errors(actual,sigma):
    measured = np.sqrt(np.mean(actual**2))
    predicted = np.sqrt(np.mean(sigma**2))
    sort = np.argsort(sigma.ravel())
    bins = [np.sqrt(np.mean(actual.ravel()[i]**2)) for i in np.array_split(sort,4)]
    return dict(observed_rms_mm=float(measured*1000),predicted_rms_mm=float(predicted*1000),
                within_rms=float((actual<=sigma).mean()),within_twice=float((actual<=2*sigma).mean()),
                by_predicted_quartile_mm=(np.array(bins)*1000).tolist())


def graph_metrics(prob,hit):
    i,j = np.triu_indices(prob.shape[-1],1)
    true = hit[...,i,j].ravel()
    scores = ((prob[...,i,j]+prob[...,j,i])*.5).ravel()
    order = np.argsort(-scores,kind='stable')
    precision = np.cumsum(true[order])/np.arange(1,len(true)+1)
    return dict(positive=int(true.sum()),blocks=len(true),base=float(true.mean()),
                average_precision=float(precision[true[order]].mean()) if true.any() else None,
                brier=float(np.square(scores-true).mean()))


def summary(z,properties,arm):
    est = CENTER+z[...,:2].clip(-1,1)*WIDTH
    diff = abs(est-properties)
    if arm:
        diff = diff[:,0]
    return dict(mass_g=float(diff[...,0].mean()*1000),friction=float(diff[...,1].mean()))


def dynamics(src,key,w):
    checked = validate(src,key)
    d = pack(src,key)
    with np.load(src/f'{key}.npz') as data:
        s,f,cmd,props,pair = (data[k] for k in ('state','force','cmd','props','pair'))
        initial = data['state0']
    truth = s[:,12::12,:,:7]
    layout = tuple(offsets(catalog()[j]) for j in d['ids'][0])
    n = len(layout)
    first,second = window(pair),window(pair,True)
    z = identify(d['p'],w,n)
    arm = key.startswith('arm')
    report = dict(capture=checked,post_worlds=len(first[0]),repeat_worlds=len(second[0]),methods={})
    for name,latent,graph in [('full',z,True),('blind',np.zeros_like(z),True),
                              ('shuffled',np.roll(z,1,axis=0),True),('no_messages',z,False)]:
        if arm:
            pred,sd,edge = push(initial[...,:7],cmd,layout,w,latent,graph)
        else:
            pred,sd,edge = forecast(initial,f,layout,w,latent,graph)
        row = metrics(pred,truth,first,second,layout)
        row['identification'] = summary(latent,props,arm)
        if arm:
            xyz,deg = distance(pred[:,-1,0],truth[:,-1,0])
            row.update(target_mm=float(xyz.mean()),target_deg=float(deg.mean()))
        if name=='full':
            xy = np.linalg.norm(pred[...,:2]-truth[...,:2],axis=-1)
            report['uncertainty'] = errors(xy[:,-1,0],sd[:,-1,0]) if arm else errors(xy,sd)
            report['contact'] = graph_metrics(edge,d['hit'])
        report['methods'][name] = row
    report['methods']['hold'] = metrics(np.broadcast_to(initial[:,None,:,:7],truth.shape),
                                        truth,first,second,layout)
    return report


def evaluate(root,key):
    path = root/'model/weights.npz'
    src = root/'data'
    if key=='robot':
        return arm_score.evaluate(root/'robot',path,'test')
    w = load_models(path)
    if key=='vision':
        atlas = json.loads((src/'atlas.json').read_text())
        file = 'test5_camera.npz'
        if (atlas['smoke'] or atlas['scan_only'] or atlas['worlds']!=list(range(8))
                or atlas['burst_hz']!=5 or digest(src/file)!=atlas['files'][file]['sha256']):
            raise ValueError('Unexpected camera recording')
        z = identify(pack(src,'test5')['p'][:8],w,5)
        return visual_score.evaluate(src,w,z)
    return dynamics(src,key,w)


KEYS = ('test3','test5','long8','armtest','vision','robot')


def save(path,result):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--keys',nargs='+',choices=KEYS,default=KEYS)
    args = p.parse_args()
    for key in args.keys:
        result = evaluate(args.root,key)
        save(args.root/f'scores/{key}.json',result)
        print(key,'complete',flush=True)
