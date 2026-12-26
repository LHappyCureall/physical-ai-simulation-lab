"""V82 transient diagnostics on the V84 matched full-policy commands."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read, compare
from . import fit, robot, windows, world


def historical_models():
    """Refit controls only on the layout split used for the published checkpoint."""
    data,masks = fit.dataset()
    record = read(windows.DIR/'fit.json')
    if (record['weights']!=digest(robot.WORLD) or record['frozen']!=digest(robot.v80.WORLD)
            or record['inputs']!=digest(windows.DIR/'windows.npz')):
        raise ValueError('Changed V82 fit')
    train,hold = (fit.subset(data,masks[k]) for k in ('train','hold'))
    features = fit.prepare(hold)
    models = {}
    for name,model,_ in fit.variants(train,record['selection']):
        if name=='joint':
            frozen = world.load()
            for k,v in frozen.state_dict().items():
                torch.testing.assert_close(v,model.state_dict()[k],atol=1.e-7,rtol=0.)
            model = frozen
        with torch.no_grad():
            outputs = model.evolve(*features,balance=name!='unconstrained',history=name!='no_memory')
        compare(fit.metrics(hold,*outputs),record['scores'][name],'historical '+name)
        models[name] = model
    return models


def executions(root):
    base = windows.base
    rows,hashes = [],{}
    cache = base.planner.load_models(robot.TERMINAL)[2]
    cache.update(rotation=base.rotation.load(),engine=base.Verifier(base.V33_WEIGHTS,workers=1))
    try:
        for split in robot.FAMILIES:
            folder = root/'paired'/split
            if (folder/'complete.txt').read_text(encoding='utf8').strip()!='OK':
                raise ValueError('Incomplete paired study')
            if read(folder/'manifest.json')['world_sha256']!=digest(robot.WORLD):
                raise ValueError('Study used another model')
            rows.extend(windows.extension(root,split,cache,hashes))
    finally:
        cache['engine'].close()
    values = {k:torch.tensor(np.asarray([r[k] for r in rows]),dtype=torch.double) for k in fit.FIELDS}
    return values,[r['key'] for r in rows],hashes


def intervals(key,delta):
    """Layout-clustered improvement interval. Reuse every overlapping window in a draw."""
    _,i = np.unique(np.asarray(key),return_inverse=True)
    n = np.bincount(i)
    total = np.bincount(i,weights=delta)
    draws = np.random.default_rng(fit.SEED).integers(len(n),size=(2000,len(n)))
    change = total[draws].sum(1)/n[draws].sum(1)
    return dict(layouts=len(n),mean=float(np.mean(delta)),ci95=np.percentile(change,[2.5,97.5]).tolist())


def reverse(peak,tail):
    """Only opposite signs with both magnitudes above 0.05 in scaled units."""
    return (peak*tail<0.)&(np.abs(peak)>.05)&(np.abs(tail)>.05)


def reversals(truth,estimate):
    hits = int((truth & estimate).sum())
    pos,pred = int(truth.sum()),int(estimate.sum())
    return dict(positive=pos,predicted=pred,hits=hits,false_alarm=pred-hits,
                recall=hits/pos if pos else None,precision=hits/pred if pred else None)


@torch.no_grad()
def score(data,keys,models):
    base,inputs = fit.prepare(data)
    out = {name:m.evolve(base,inputs,balance=name!='unconstrained',history=name!='no_memory')
           for name,m in models.items()}
    old,aux = models['joint'].prior(*(data[k] for k in fit.INPUTS),details=True)
    torch.testing.assert_close(base,old,rtol=0.,atol=0.)
    reports = {'v78':fit.metrics(data,base)}
    for name,prediction in out.items():
        reports[name] = fit.metrics(data,*prediction)
    # Scale angular momenta for readability after evaluating the model in SI.
    truth = data['trace'][:,:,8:11].numpy()*1000.
    peak = data['momentum'][:,:,2].numpy()*1000.
    expected = data['balance'].numpy()*1000.
    estimate = out['joint'][1]['inc'].numpy()*1000.
    peaks = {'v78':old[:,:,9].numpy()*1000.,'joint':out['joint'][0][:,:,9].numpy()*1000.}
    tails = {'v78':aux[:,:,3:6].numpy()*1000.,'joint':out['joint'][1]['tail'].numpy()*1000.}
    err = {k:np.abs(v-truth).mean(-1) for k,v in tails.items()}
    angles = {k:fit.degrees(v[:,:,2:6],data['actual'][:,:,0,3:]).numpy()
              for k,v in [('v78',base),('joint',out['joint'][0])]}
    diagnostic = []
    for j in range(4):
        use = data['h'].numpy()>j
        keys_j = np.asarray(keys)[use]
        target = reverse(peak[use,j],truth[use,j,-1])
        estimate_j = estimate[use,j]
        label = expected[use,j]
        defect = np.abs(estimate_j[...,0]+estimate_j[...,1]-estimate_j[...,2])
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
        diagnostic.append(dict(n=int(use.sum()),models=details,
            max_defect=float(defect.max()),
            increment_mae=np.abs(estimate_j-label).mean((0,1)).tolist(),
            zero_mae=np.abs(label).mean((0,1)).tolist(),
            tail_gain=intervals(keys_j,(err['v78']-err['joint'])[use,j]),
            angle_gain=intervals(keys_j,(angles['v78']-angles['joint'])[use,j])))
    records = []
    for i,key in enumerate(keys):
        n = int(data['h'][i])
        records.append(dict(layout=key,push=6-n,
            measured_peak=peak[i,:n].tolist(),measured_tail=truth[i,:n].tolist(),
            measured_changes=expected[i,:n].tolist(),estimated_changes=estimate[i,:n].tolist(),
            **{k:dict(peak=peaks[k][i,:n].tolist(),tail=tails[k][i,:n].tolist()) for k in tails}))
    return dict(metrics=reports,diagnostic=diagnostic,records=records)


def audit(root=robot.ROOT,publish=False,historical=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dst = windows.DIR/'hold.json' if historical else root/'momentum.json'
    if publish and dst.exists():
        raise FileExistsError(dst)
    if historical:
        models = historical_models()
        data,masks = fit.dataset()
        with np.load(windows.DIR/'windows.npz',allow_pickle=False) as z:
            keys = z['key'][masks['hold']].tolist()
        result = score(fit.subset(data,masks['hold']),keys,models)
        result.update(windows=digest(windows.DIR/'windows.npz'))
    else:
        if digest(robot.WORLD)!=read(windows.DIR/'fit.json')['weights']:
            raise ValueError('Unexpected V82 model')
        data,keys,hashes = executions(root)
        result = score(data,keys,{'joint':world.load()})
        rollout = read(root/'rollout.json')['paired']['full']['reference']['all']
        for j,row in enumerate(result['metrics']['joint'],1):
            same = rollout[str(j)]
            if row['n']!=same['windows']:
                raise ValueError('Mismatched test population')
            for variant,key in [('joint','after'),('v78','before')]:
                err = result['metrics'][variant][j-1]['so3_deg']['mean']
                np.testing.assert_allclose(err,same['rotation_deg'][key],rtol=0.,atol=1.e-4)
        result.update(rollout=digest(root/'rollout.json'),sources=hashes)
    result.update(training=digest(windows.DIR/'fit.json'),bootstrap=2000,seed=fit.SEED,
                  units='Records and diagnostics in 0.001 kg m²/s, angles in degrees. Changes ordered target, rest, net.')
    if publish:
        save(dst,result)
    else:
        compare(result,read(dst),'V82 momentum')
    print(result['diagnostic'][-1])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--historical',action='store_true')
    audit(**vars(cli.parse_args()))
