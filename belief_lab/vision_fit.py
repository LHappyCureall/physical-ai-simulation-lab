"""V149. Historical RGB-D noise, independent repeated views and recursive replay."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from . import vision

ARCHIVE = Path(__file__).resolve().parents[1]/'reference'
FAMILIES = ('low','high','west','east')


def read_record(path,files):
    key = path.relative_to(ARCHIVE).as_posix()
    if key in files:
        raise ValueError('Repeated archive source')
    files[key] = digest(path)
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in ('state','phase','ticks','observed','actions','pre_pose',
                                 'pre_ticks','servo_pose','servo_ticks')}


def examples(z):
    for i,t in enumerate(z['pre_ticks']):
        k = np.searchsorted(z['ticks'],t,side='right')-1
        yield True,z['observed'][k],None,[(0,z['pre_pose'][i],z['state'][t,:,:7])]
    for k,cmd in enumerate(z['actions']):
        if not k:
            continue
        start,end = z['ticks'][k:k+2]
        begin = int(start+np.flatnonzero(z['phase'][start:end]==2)[0])
        ticks = z['servo_ticks']
        idx = np.flatnonzero((ticks>=begin)&(ticks<end))
        if len(idx):
            yield False,z['observed'][k],cmd,[(int(ticks[j])-begin,z['servo_pose'][j],z['state'][ticks[j],:,:7]) for j in idx]


def twin_errors(a,b):
    """Only compare visible estimates of *identical* instantaneous body states."""
    for name in ('pre','servo'):
        common,ia,ib = np.intersect1d(a[name+'_ticks'],b[name+'_ticks'],return_indices=True)
        for t,i,j in zip(common,ia,ib,strict=True):
            if not np.array_equal(a['state'][t],b['state'][t]):
                continue
            p,q = a[name+'_pose'][i],b[name+'_pose'][j]
            visible = np.isfinite(p).all(1)&np.isfinite(q).all(1)
            if visible.any():
                yield 1000*(p[visible,:2]-q[visible,:2])


def dataset():
    files = {}
    train,holdout,twins = [],[],[]
    for archive,fold in [('phase',train),('brake',train),('repeat',holdout)]:
        for s in FAMILIES:
            for i in range(27):
                path = ARCHIVE/archive/'paired'/s/f'full-{i:03d}.npz'
                fold.extend(examples(read_record(path,files)))
    for s in FAMILIES:
        for i in range(3):
            path = ARCHIVE/'repeat/ablate'/s
            a,b = [read_record(path/f'{m}-{i:03d}.npz',files) for m in ('full','twin')]
            twins.extend(twin_errors(a,b))
            train.extend(examples(a))
            train.extend(examples(b))
    return train,holdout,np.concatenate(twins),files


def fit(train,twins):
    x,y,anchors = [],[],[]
    for pre,start,_,frames in train:
        for _,pose,truth in frames:
            seen = np.isfinite(pose).all(1)
            if seen.any():
                x.append(vision.features(pose[seen],start[seen],pre))
                y.append(1000*(pose[seen,:2]-truth[seen,:2]))
                if pre:
                    anchors.append(1000*(start[seen,:2]-truth[seen,:2]))
    x,y = np.concatenate(x),np.concatenate(y)
    # Huber iterations limit the influence of gross registration swaps.
    w = np.ones((len(x),1))
    for _ in range(5):
        bias = np.linalg.solve(x.T@(w*x)+np.eye(vision.N)*4.,x.T@(w*y))
        residual = y-np.clip(x@bias,-.65,.65)
        w = np.minimum(1.,.45/np.maximum(np.linalg.norm(residual,axis=1,keepdims=True),1.e-9))
    floor = np.maximum(.01**2,.5*np.minimum(twins**2,.4**2).mean(axis=0))
    noise = np.zeros((2,2,2))
    for pre in (0,1):
        for oblique in (0,1):
            rows = residual[(x[:,16]==pre)&((x[:,5]>.60)==oblique)]
            noise[pre,oblique] = np.maximum(floor,np.minimum(rows**2,1.).mean(axis=0))
    anchor = np.maximum(floor,np.minimum(np.concatenate(anchors)**2,.4**2).mean(axis=0))
    return dict(bias=bias,noise=noise,anchor=anchor,floor=floor)


def angles(a,b):
    u,v = (x[:,3:].astype(float) for x in (a,b))
    dot = (u*v).sum(1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1))
    return np.rad2deg(2.*np.arccos(np.minimum(1.,abs(dot))))


def stats(raw):
    if not raw:
        raise ValueError('Empty validation')
    r = np.concatenate(raw)
    def score(rows):
        if not len(rows):
            return None
        return dict(samples=len(rows),mean_mm=float(rows[:,0].mean()),p95_mm=float(np.percentile(rows[:,0],95)),
                    mean_deg=float(rows[:,1].mean()),over_2mm=int((rows[:,0]>2.).sum()),
                    over_30deg=int((rows[:,1]>30.).sum()))
    def group(x):
        return dict(measured=score(x[:,:2]),recursive=score(x[:,2:4]))
    return dict(all=group(r),moving=group(r[r[:,4]>2.]),quiet=group(r[r[:,4]<=2.]),
                extreme=group(r[(r[:,0]>2.)|(r[:,1]>30.)]))


def evaluate(data):
    values = [[],[]]
    missing = [0,0]
    frames = [0,0]
    for pre,start,cmd,series in data:
        tracker = vision.Filter()
        for tick,pose,true in series:
            out = vision.preflight(pose,start) if pre else tracker.update(pose,start,cmd,tick)
            seen = np.isfinite(pose).all(1)
            missing[pre] += int((~seen).sum())
            frames[pre] += 1
            if not np.array_equal(seen,np.isfinite(out).all(1)):
                raise ValueError('Changed visibility')
            if seen.any():
                a,b,c = (p[seen] for p in (pose,out,true))
                error = lambda x,y: 1000*np.linalg.norm(x[:,:2]-y[:,:2],axis=1)
                values[pre].append(np.column_stack((error(a,c),angles(a,c),error(b,c),
                                                    angles(b,c),error(c,start[seen]))))
    return {name:dict(**stats(values[i]),missing=missing[i],frames=frames[i])
            for i,name in enumerate(('servo','pre'))}


def audit(publish=False):
    root = vision.ROOT
    dest = root/'fit.json'
    train,held,jitter,files = dataset()
    model = fit(train,jitter)
    if publish:
        if vision.WEIGHTS.exists() or dest.exists():
            raise FileExistsError(root)
        root.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(vision.WEIGHTS,**model)
    for k,v in model.items():
        np.testing.assert_allclose(v,vision.load()[k],atol=1.e-9,rtol=0.)
    report = dict(training=evaluate(train),holdout=evaluate(held),
                  noise_variance_mm2=model['noise'].tolist(),anchor_mm2=model['anchor'].tolist(),
                  paired=dict(samples=len(jitter),floor_mm2=model['floor'].tolist(),
                              mean_difference_mm=float(np.mean(np.linalg.norm(jitter,axis=1)))),
                  sources=files,weights=digest(vision.WEIGHTS))
    if publish:
        save(dest,report)
    else:
        compare(report,read(dest),'RGB-D calibration')
    print(report['paired'])
    print(report['holdout'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
