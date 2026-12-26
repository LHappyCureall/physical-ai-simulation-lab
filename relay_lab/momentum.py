"""V90 diagnostics for angular impulse, physical reversals and pose stability."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch

from bound_lab.momentum import reverse, reversals
from recovery_lab.momentum import average_precision, motion_records, push_numbers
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
                raise ValueError('Incomplete V92 paired study')
            if read(folder/'manifest.json')['world_sha256']!=digest(robot.WORLD):
                raise ValueError('Study used another world model')
            rows.extend(windows.extension(root,split,cache,hashes))
    finally:
        cache['engine'].close()
    if not rows:
        raise ValueError('No commands for the motion audit')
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


def first_reversal(peak,tail):
    """Classify the earliest opposing sample. Index zero denotes no sampled reversal."""
    change = reverse(peak[:,None],tail)
    return np.where(change.any(1),1+change.argmax(1),0)


def phases(target,estimate):
    bins = np.zeros((4,4),dtype=int)
    np.add.at(bins,(target,estimate),1)
    ii = np.arange(1,4)
    return dict(matrix=bins.tolist(),correct_times=int(bins[ii,ii].sum()),
                **reversals(target!=0,estimate!=0))


@torch.no_grad()
def score(data,keys,model):
    base,inputs,old = fit.prepare(data)
    torch.testing.assert_close(model.prior.state_dict(),world.load(robot.v88.WORLD).state_dict(),
                               rtol=0.,atol=0.)
    new,aux = model.evolve(base,inputs)
    torch.testing.assert_close(new,model(*(data[k] for k in fit.INPUTS)),rtol=0.,atol=1.e-10)
    torch.testing.assert_close(base[...,:2],new[...,:2],rtol=0.,atol=0.)
    metrics = dict(v86=fit.metrics(data,base,old),joint=fit.metrics(data,new,aux))
    truth = data['trace'][:,:,8:11].numpy()*1000.
    peak = data['momentum'][:,:,2].numpy()*1000.
    expected = data['balance'].numpy()*1000.
    estimate = aux['inc'].numpy()*1000.
    raw = aux['raw'].numpy()*1000.
    outputs = dict(v86=base,joint=new)
    peaks = {k:v[...,9].numpy()*1000. for k,v in outputs.items()}
    tails = {'v86':old['tail'].numpy()*1000.,'joint':aux['tail'].numpy()*1000.}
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
        first = first_reversal(peak[use,j],truth[use,j])
        for k,v in tails.items():
            difference = np.abs(v[use,j]-truth[use,j])
            sign = reverse(peaks[k][use,j],v[use,j,-1])
            details[k] = dict(tail_mae=difference.mean(0).tolist(),
                              tail_mean=float(difference.mean()),
                              reversed_tail_mae=float(difference[target].mean()) if target.any() else None,
                              first=phases(first,first_reversal(peaks[k][use,j],v[use,j])),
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
        by_time = {}
        for i,ms in enumerate((25,50,100)):
            true = reverse(peak[use,j],truth[use,j,i])
            ranking = aux['phase_logits'][use,j,i].numpy()
            by_time[str(ms)] = dict(
                classifier=dict(average_precision=average_precision(true,ranking),
                                **reversals(true,ranking>=float(model.threshold))),
                **{k:reversals(true,reverse(peaks[k][use,j],v[use,j,i])) for k,v in tails.items()})
        diagnostic.append(dict(n=int(use.sum()),models=details,classifier=classifier,
            at_ms=by_time,
            repeat_contact=repeated,
            raw_defect_mae=float(np.abs(pred[...,0]+pred[...,1]-pred[...,2]).mean()),
            max_defect=float(defect.max()),increment_mae=np.abs(inc-label).mean((0,1)).tolist(),
            zero_mae=np.abs(label).mean((0,1)).tolist(),
            tail_gain=intervals(keys_j,(err['v86']-err['joint'])[use,j]),
            angle_gain=intervals(keys_j,(angles['v86']-angles['joint'])[use,j])))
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
    if (record['weights']!=digest(robot.WORLD) or record['frozen']!=digest(robot.v88.WORLD)
            or record['inputs']!=digest(windows.DIR/'windows.npz')):
        raise ValueError('Unexpected V90 training inputs or weights')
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
            for variant,key in [('joint','after'),('v86','before')]:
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
        compare(result,read(dst),'V90 momentum')
    d = result['diagnostic'][-1]
    print(d['n'],d['angle_gain'],d['tail_gain'],d['at_ms']['100'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--historical',action='store_true')
    audit(**vars(cli.parse_args()))
