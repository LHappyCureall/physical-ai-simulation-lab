"""Chronological replay and guarded checkpoint selection. No V56 data are opened."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from continual_lab import experience, response, robot as v51, train as old
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read, compare
from . import robot


def assemble(root):
    base = v51.MODEL.with_name('examples.npz')
    with np.load(base,allow_pickle=False) as archive:
        data = {k:archive[k] for k in archive.files}
    inputs = dict(v51=digest(v51.MODEL),archive=digest(base))
    rows = []
    for group in robot.ADAPT:
        modes,_,layouts = robot.protocol(group)
        for split in ('low','high'):
            folder = root/group/split
            meta = read(folder/'manifest.json')
            if (meta['block']!=group or meta['split']!=split or
                    meta['recordings']!=[f'{modes[0]}-{i:03d}' for i in range(len(layouts(split)))]):
                raise ValueError('Unexpected exploration schedule')
            for name in meta['recordings']:
                stem = folder/name
                for ext in ('.json','.npz'):
                    key = (stem.relative_to(root)).as_posix()+ext
                    inputs[key] = digest(stem.with_suffix(ext))
                    if inputs[key]!=meta['sources'][name+ext]:
                        raise ValueError('Damaged V55 source')
                for k,x,y,event in experience.records(stem):
                    rows.append(('new_'+group,stem.relative_to(root).as_posix(),k,x,y,event))
    for key,values in zip(('role','source','stroke','x','y','event'),zip(*rows)):
        data[key] = np.concatenate((data[key],np.asarray(values)))
    return data,inputs


def fit(data):
    """V51 response trunk, 8 fresh + 24 historical examples per update."""
    roles = data['role']
    initial = response.load(v51.MODEL)['full']
    net = {k:initial[k] for k in response.SHAPES}
    memory = np.flatnonzero(np.isin(roles,old.STREAM))
    keep = np.flatnonzero(roles=='retention')
    check = np.flatnonzero(roles=='new_validation')
    anchor = old.evaluate(net,data,keep)
    report = []
    snapshots = {}
    for step,group in enumerate(('round1','round2'),1):
        ids = np.flatnonzero(roles=='new_'+group)
        if not len(ids) or np.intersect1d(memory,np.r_[ids,check,keep]).size:
            raise ValueError('Bad training stream')
        candidate,n = old.update(net,data,ids,memory,550+step)
        # A fixed line search allows smaller updates when transfer is weak.
        before = old.evaluate(net,data,keep)
        prev = old.evaluate(net,data,check)
        trials = []
        best,best_loss,alpha = net,old.losses(prev),0.
        for a in (1.,.5,.25,.125):
            proposal = {k:net[k]+a*(candidate[k]-net[k]) for k in net}
            val = old.evaluate(proposal,data,check)
            retain = old.evaluate(proposal,data,keep)
            issues = old.gate(before,retain,anchor,prev,val)
            trials.append(dict(alpha=a,retention=retain,validation=val,veto=issues))
            if not issues and old.losses(val)<best_loss:
                best,best_loss,alpha = proposal,old.losses(val),a
        net = best
        snapshots.update({group+'_'+k:v for k,v in net.items()})
        report.append(dict(group=group,examples=len(ids),replay=len(memory),steps=n,alpha=alpha,
                           rollback=not alpha,retention_before=before,validation_before=prev,
                           proposals=trials,retention_after=old.evaluate(net,data,keep),
                           validation_after=old.evaluate(net,data,check)))
        memory = np.r_[memory,ids]
    return net,report,snapshots


def train(root=robot.ROOT,*,publish=False):
    dst = root/'learning'
    data,inputs = assemble(root)
    net,history,snapshots = fit(data)
    with np.load(v51.MODEL,allow_pickle=False) as prior:
        weights = {k:prior[k] for k in prior.files}
    weights.update({'full_'+k:v for k,v in net.items()})
    report = dict(sessions=history,inputs=inputs,limits=old.LIMIT,layouts=robot.independence())
    if publish:
        dst.mkdir(parents=True,exist_ok=False)
    for name,arrays in [('weights',weights),('checkpoints',snapshots),('examples',data)]:
        path = dst/(name+'.npz')
        if publish:
            np.savez_compressed(path,**arrays)
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!=set(arrays):
                raise ValueError('Missing arrays')
            for k,a in arrays.items():
                if a.dtype.kind=='f':
                    np.testing.assert_allclose(z[k],a,atol=1.e-8,rtol=1.e-6)
                else:
                    np.testing.assert_array_equal(z[k],a)
        report[name+'_sha256'] = digest(path)
    response.load(dst/'weights.npz')
    if publish:
        save(dst/'training.json',report)
    else:
        compare(report,read(dst/'training.json'),'V55 adaptation')
    for stage in history:
        print(stage['group'],stage['examples'],stage['alpha'],stage['validation_after'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    train(args.root,publish=args.publish)
