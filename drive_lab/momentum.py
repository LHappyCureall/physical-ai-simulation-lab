"""V78 transient diagnostics on the V80 matched full-policy commands."""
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
    if (record['weights']!=digest(robot.WORLD) or record['frozen']!=digest(robot.v76.WORLD)
            or record['inputs']!=digest(windows.DIR/'windows.npz')):
        raise ValueError('Changed V78 fit')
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
            outputs = model.evolve(*features,transfer=name!='no_transfer')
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


@torch.no_grad()
def score(data,keys,models):
    base,inputs = fit.prepare(data)
    out = {name:m.evolve(base,inputs,transfer=name!='no_transfer') for name,m in models.items()}
    reports = {'v74':fit.metrics(data,base)}
    for name,prediction in out.items():
        reports[name] = fit.metrics(data,*prediction)
    trace = data['trace'].numpy()
    observed = data['momentum'].numpy()*1000.
    after = trace[:,:,8:11]*1000.
    old = base[:,:,7:10].numpy()*1000.
    new = out['joint'][0][:,:,7:10].numpy()*1000.
    curve = out['joint'][1].numpy()
    def mae(a):
        return np.abs(a-after).mean(2)
    error = dict(zero=mae(0.),v74_constant=mae(old[:,:,2:3]),v78_constant=mae(new[:,:,2:3]),
                 v78=mae(curve[:,:,3:6]*1000.))
    diagnostic = []
    for j in range(4):
        use = data['h'].numpy()>j
        selected = np.asarray(keys)[use]
        contact = use & (trace[:,j,1]>0)
        impulse = np.abs((new-observed)[use,j])
        peak = np.linalg.norm((old-observed)[use,j],axis=1)-np.linalg.norm(impulse,axis=1)
        labels = trace[contact,j][:,[4,7]]*1000.
        change = curve[contact,j,1:3]*1000.
        active = np.abs(observed[use,j,2])>.05
        reversal = (observed[use,j,2]*after[use,j,2]<0)&(np.abs(after[use,j,2])>.05)&active
        diagnostic.append(dict(n=int(use.sum()),contact_n=int(contact.sum()),
            spike_reversals=int(reversal.sum()),nontrivial_peaks=int(active.sum()),
            contact_delta_mae=np.mean(np.abs(labels-change),axis=0).tolist() if contact.any() else None,
            contact_zero_mae=np.abs(labels).mean(0).tolist() if contact.any() else None,
            tail_mae={k:float(v[use,j].mean()) for k,v in error.items()},
            decay_gain=intervals(selected,(error['v78_constant']-error['v78'])[use,j]),
            peak_gain=intervals(selected,peak)))
    records = []
    for i,key in enumerate(keys):
        n = int(data['h'][i])
        records.append(dict(layout=key,push=6-n,measured=observed[i,:n].tolist(),
            v74=old[i,:n].tolist(),v78=new[i,:n].tolist(),observed_tail=after[i,:n].tolist(),
            predicted_tail=(curve[i,:n,3:6]*1000.).tolist(),rate=curve[i,:n,7].tolist(),
            target_pair_ns=trace[i,:n,0].tolist(),predicted_pair_ns=curve[i,:n,0].tolist(),
            measured_changes=(trace[i,:n][:,[4,7]]*1000.).tolist(),
            predicted_changes=(curve[i,:n,1:3]*1000.).tolist()))
    return dict(metrics=reports,diagnostic=diagnostic,records=records)


def audit(root=robot.ROOT,publish=False,historical=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dst = windows.DIR/'hold.json' if historical else root/'momentum.json'
    if publish and dst.exists():
        raise FileExistsError(dst)
    models = historical_models()
    if historical:
        data,masks = fit.dataset()
        with np.load(windows.DIR/'windows.npz',allow_pickle=False) as z:
            keys = z['key'][masks['hold']].tolist()
        result = score(fit.subset(data,masks['hold']),keys,models)
        result.update(windows=digest(windows.DIR/'windows.npz'))
    else:
        data,keys,hashes = executions(root)
        result = score(data,keys,models)
        rollout = read(root/'rollout.json')['paired']['full']['reference']['all']
        for j,row in enumerate(result['metrics']['joint'],1):
            same = rollout[str(j)]
            if row['n']!=same['windows']:
                raise ValueError('Mismatched test population')
            for variant,key in [('joint','after'),('v74','before')]:
                err = result['metrics'][variant][j-1]['so3_deg']['mean']
                np.testing.assert_allclose(err,same['rotation_deg'][key],rtol=0.,atol=1.e-4)
        result.update(rollout=digest(root/'rollout.json'),sources=hashes)
    result.update(training=digest(windows.DIR/'fit.json'),bootstrap=2000,seed=fit.SEED,
                  units='Records and diagnostics use 0.001 kg m²/s, N·s, s^-1. curve_mae uses SI.')
    if publish:
        save(dst,result)
    else:
        compare(result,read(dst),'V78 momentum')
    print(result['diagnostic'][-1])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--historical',action='store_true')
    audit(**vars(cli.parse_args()))
