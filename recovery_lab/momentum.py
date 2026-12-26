"""V86 diagnostics for angular impulse, physical reversals and pose stability."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch

from bound_lab.momentum import reverse, reversals
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import fit, robot, windows, world


BOOTSTRAP = 2000


def executions(root):
    """Predict from each initial observation only. Measure the labels separately."""
    base = windows.base
    rows,hashes = [],{}
    cache = base.planner.load_models(robot.TERMINAL)[2]
    cache.update(rotation=base.rotation.load(),engine=base.Verifier(base.V33_WEIGHTS,workers=1))
    try:
        for split in robot.FAMILIES:
            folder = root/'paired'/split
            if (folder/'complete.txt').read_text(encoding='utf8').strip()!='OK':
                raise ValueError('Incomplete V88 paired study')
            if read(folder/'manifest.json')['world_sha256']!=digest(robot.WORLD):
                raise ValueError('Study used another world model')
            rows.extend(windows.extension(root,split,cache,hashes))
    finally:
        cache['engine'].close()
    values = {k:torch.tensor(np.asarray([r[k] for r in rows]),dtype=torch.double) for k in fit.FIELDS}
    return values,[r['key'] for r in rows],hashes


def intervals(key,delta):
    """Resample whole layouts, including every overlapping window in a cluster."""
    _,i = np.unique(np.asarray(key),return_inverse=True)
    n = np.bincount(i)
    total = np.bincount(i,weights=delta)
    draws = np.random.default_rng(fit.SEED).integers(len(n),size=(BOOTSTRAP,len(n)))
    change = total[draws].sum(1)/n[draws].sum(1)
    return dict(layouts=len(n),mean=float(np.mean(delta)),ci95=np.percentile(change,[2.5,97.5]).tolist())


def average_precision(labels,scores):
    """Average precision at distinct thresholds, including ties as a single group."""
    if not labels.any():
        return None
    idx = np.argsort(-scores,kind='stable')
    use = np.r_[scores[idx][1:]!=scores[idx][:-1],True]
    tp = labels[idx].astype(float).cumsum()[use]
    precision = tp/np.flatnonzero(np.r_[False,use])
    return float(precision@np.diff(np.r_[0.,tp])/tp[-1])


def push_numbers(keys,horizons):
    """Number the recorded post-probe commands even when an episode ends early."""
    counts = {}
    for key in keys:
        counts[key] = 1+counts.get(key,0)
    pushes = [counts[key]-int(h)+2 for key,h in zip(keys,horizons,strict=True)]
    if (any(p<2 or p>5 for p in pushes) or len(set(zip(keys,pushes)))!=len(keys)):
        raise ValueError('Inconsistent executed windows')
    return pushes


def motion_records(keys,data,truth,peaks,tails,expected,estimate,scores):
    result = []
    pushes = push_numbers(keys,data['h'])
    for i,key in enumerate(keys):
        n = int(data['h'][i])
        result.append(dict(layout=key,push=pushes[i],onsets=data['trace'][i,:n,1].long().tolist(),
                           measured_peak=(data['momentum'][i,:n,2]*1000.).tolist(),
                           measured_tail=truth[i,:n].tolist(),measured_changes=expected[i,:n].tolist(),
                           estimated_changes=estimate[i,:n].tolist(),scores=scores[i,:n].tolist(),
                           **{k:dict(peak=peaks[k][i,:n].tolist(),tail=tails[k][i,:n].tolist()) for k in tails}))
    return result


@torch.no_grad()
def score(data,keys,model):
    base,inputs,old = fit.prepare(data)
    torch.testing.assert_close(model.prior.state_dict(),world.load(robot.v84.WORLD).state_dict(),
                               rtol=0.,atol=0.)
    new,aux = model.evolve(base,inputs)
    torch.testing.assert_close(new,model(*(data[k] for k in fit.INPUTS)),rtol=0.,atol=1.e-10)
    torch.testing.assert_close(base[...,:2],new[...,:2],rtol=0.,atol=0.)
    metrics = dict(v82=fit.metrics(data,base,old),joint=fit.metrics(data,new,aux))
    truth = data['trace'][:,:,8:11].numpy()*1000.
    peak = data['momentum'][:,:,2].numpy()*1000.
    expected = data['balance'].numpy()*1000.
    estimate = aux['inc'].numpy()*1000.
    raw = aux['raw'].numpy()*1000.
    outputs = dict(v82=base,joint=new)
    peaks = {k:v[...,9].numpy()*1000. for k,v in outputs.items()}
    tails = {'v82':old['tail'].numpy()*1000.,'joint':aux['tail'].numpy()*1000.}
    err = {k:np.abs(v-truth).mean(-1) for k,v in tails.items()}
    angles = {k:fit.degrees(v[:,:,2:6],data['actual'][:,:,0,3:]).numpy() for k,v in outputs.items()}
    diagnostic = []
    scores = aux['score'].numpy()
    contact_strokes = (data['trace'][:,:,1].numpy()>0).cumsum(1)
    for j in range(4):
        use = data['h'].numpy()>j
        keys_j = np.asarray(keys)[use]
        target = reverse(peak[use,j],truth[use,j,-1])
        label,inc,pred = expected[use,j],estimate[use,j],raw[use,j]
        defect = np.abs(inc[...,0]+inc[...,1]-inc[...,2])
        if defect.max()>1.e-8:
            raise ValueError('Angular balance projection failed')
        details = {}
        for k,v in tails.items():
            difference = np.abs(v[use,j]-truth[use,j])
            sign = reverse(peaks[k][use,j],v[use,j,-1])
            details[k] = dict(tail_mae=difference.mean(0).tolist(),
                              tail_mean=float(difference.mean()),
                              reversed_tail_mae=float(difference[target].mean()) if target.any() else None,
                              reversal=reversals(target,sign))
            for field,value in metrics[k][j]['reversal'].items():
                if field!='f1' and details[k]['reversal'][field]!=value:
                    raise ValueError('Inconsistent physical reversal count')
        s = scores[use,j]
        classifier = dict(average_precision=average_precision(target,s),positive_fraction=float(target.mean()),
                          **reversals(target,s>=float(model.threshold)))
        # Count distinct contact-bearing pushes, including the predicted one.
        # Multiple onsets within one push do not satisfy the repeat condition.
        active = contact_strokes[use,j]>=2
        repeated = dict(n=int(active.sum()))
        if active.any():
            occurred = target[active]
            decision = s[active]>=float(model.threshold)
            repeated['classifier'] = reversals(occurred,decision)
            idx = use & (contact_strokes[:,j]>=2)
            for k in tails:
                event = reverse(peaks[k][idx,j],tails[k][idx,j,-1])
                repeated[k] = dict(so3_deg=float(angles[k][idx,j].mean()),
                                   tail_mae=float(err[k][idx,j].mean()),
                                   **reversals(occurred,event))
        diagnostic.append(dict(n=int(use.sum()),models=details,classifier=classifier,
            repeat_contact=repeated,
            raw_defect_mae=float(np.abs(pred[...,0]+pred[...,1]-pred[...,2]).mean()),
            max_defect=float(defect.max()),increment_mae=np.abs(inc-label).mean((0,1)).tolist(),
            zero_mae=np.abs(label).mean((0,1)).tolist(),
            tail_gain=intervals(keys_j,(err['v82']-err['joint'])[use,j]),
            angle_gain=intervals(keys_j,(angles['v82']-angles['joint'])[use,j])))
    family = {}
    for s in robot.FAMILIES:
        mask = np.asarray([k.split('/')[1]==s for k in keys])&(data['h'].numpy()==4)
        family[s] = dict(n=int(mask.sum()),**{k:float(a[mask,3].mean()) if mask.any() else None
                                              for k,a in angles.items()})
    return dict(metrics=metrics,diagnostic=diagnostic,by_family_four=family,
                records=motion_records(keys,data,truth,peaks,tails,expected,estimate,scores))


def audit(root=robot.ROOT,publish=False,historical=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dst = windows.DIR/'hold.json' if historical else root/'momentum.json'
    if publish and dst.exists():
        raise FileExistsError(dst)
    record = read(windows.DIR/'fit.json')
    if (record['weights']!=digest(robot.WORLD) or record['frozen']!=digest(robot.v84.WORLD)
            or record['inputs']!=digest(windows.DIR/'windows.npz')):
        raise ValueError('Unexpected V86 training inputs or weights')
    if historical:
        data,masks = fit.dataset()
        with np.load(windows.DIR/'windows.npz',allow_pickle=False) as z:
            keys = z['key'][masks['hold']].tolist()
        result = score(fit.subset(data,masks['hold']),keys,world.load())
        for k,v in result['metrics'].items():
            compare(v,record['scores'][k],'Historical '+k)
        result.update(windows=digest(windows.DIR/'windows.npz'))
    else:
        data,keys,hashes = executions(root)
        result = score(data,keys,world.load())
        full = read(root/'rollout.json')['paired']['full']
        rollout = full['reference']['all']
        expected = {(c['split'],c['case'],w['push']):[s['onsets'] for s in w['steps']]
                    for c in full['cases'] for w in c['windows']}
        observed = {}
        for r in result['records']:
            _,family,i = r['layout'].split('/')
            observed[family,int(i),r['push']] = np.cumsum(r['onsets']).tolist()
        if expected!=observed:
            raise ValueError('Different pushes or contact events')
        for j,row in enumerate(result['metrics']['joint'],1):
            same = rollout[str(j)]
            repeat = result['diagnostic'][j-1]['repeat_contact']
            reference = full['reference']['repeat_contact'][str(j)]
            if row['n']!=same['windows'] or repeat['n']!=reference['windows']:
                raise ValueError('Mismatched test population')
            for variant,key in [('joint','after'),('v82','before')]:
                err = result['metrics'][variant][j-1]['so3_deg']['mean']
                np.testing.assert_allclose(err,same['rotation_deg'][key],rtol=0.,atol=1.e-4)
                if repeat['n']:
                    np.testing.assert_allclose(repeat[variant]['so3_deg'],
                        reference['rotation_deg'][key],rtol=0.,atol=1.e-4)
        result.update(rollout=digest(root/'rollout.json'),sources=hashes)
    result.update(training=digest(windows.DIR/'fit.json'),bootstrap=BOOTSTRAP,seed=fit.SEED,
                  units='Momentum in 0.001 kg m²/s, angles in degrees. Increments ordered target, rest, net.')
    if publish:
        save(dst,result)
    else:
        compare(result,read(dst),'V86 momentum')
    print(result['diagnostic'][-1])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--historical',action='store_true')
    audit(**vars(cli.parse_args()))
