"""V170. Learn when to observe from archived second-stroke motion only."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from object_lab.score import save
from object_lab.observations import digest
from pose_lab.audit import compare,read
from . import clock


def mass(a):
    return a/max(a.sum(),1.e-8)


def target(z,events):
    n = len(clock.TICKS)
    origin = int(z['servo_ticks'][0])-events[0]['tick']
    paddle = z['paddle'][origin:origin+n-1].sum(1)
    xy = z['state'][origin:origin+n,:,:2].astype(float)*1000.
    d = np.linalg.norm(xy[:,1:]-1000*z['state'][0,1:,:2],axis=-1).max(axis=1)
    growth = np.maximum(0.,np.diff(d))*(d[:-1]<20.)
    # Emphasize rapid approach to the safety boundary, including before first crossing.
    activity = (.4*mass(paddle)+.4*mass(growth*(1.+d[:-1]/10.))+
                .2*mass(np.linalg.norm(np.diff(xy[:,0],axis=0),axis=-1)))
    first = np.flatnonzero(paddle>.0001)
    if len(first):
        activity[first[0]] += .5
    return np.r_[0.,mass(activity)],int(first[0]+1) if len(first) else None


def rows(folder,files,triggered):
    items = []
    parent = clock.ROOT.parents[1]
    for p in sorted((parent/folder/'paired').glob('*/full-*.json')):
        files[p.relative_to(parent).as_posix()] = digest(p)
        log = read(p)
        if len(log['actions'])<2:
            continue
        e = log['events'][1]
        if not e:
            continue
        base = [v['tick'] for v in e if not v.get('extra_frame')]
        extra = {v['tick'] for v in e if v.get('extra_frame')}
        if triggered and not extra:
            continue
        q = p.with_suffix('.npz')
        files[q.relative_to(parent).as_posix()] = digest(q)
        with np.load(q) as z:
            y,first = target(z,e)
        if y.sum()>0:
            items.append((base,extra,log['actions'][1],log['plans'][1],y,first))
    return items


def score(items,model):
    stats = []
    for base,old,cmd,plan,y,first in items:
        new = clock.allocate(base,old,cmd,plan,model=model)
        if len(new)!=len(old):
            raise ValueError('Exposure count changed')
        def measure(t):
            ticks = sorted(t|set(base))
            delay = None if first is None else min((u-first for u in ticks if u>=first),default=180)
            return float(clock.VALUE[ticks].max(0)@y),delay
        stats.append((measure(old),measure(new),len(old-new)))
    def summarize(i):
        dt = [s[i][1] for s in stats if s[i][1] is not None]
        return dict(coverage=float(np.mean([s[i][0] for s in stats])),contacts=len(dt),
                    mean_wait_ms=float(np.mean(dt)*1000./240),p95_wait_ms=float(np.percentile(dt,95)*1000./240))
    return dict(trials=len(items),midpoint=summarize(0),optimized=summarize(1),
                retimed=sum(v for _,_,v in stats),extra=sum(len(r[1]) for r in items))


def train(publish=False):
    files = {}
    train = [r for s in ('belief','steady','choice') for r in rows(s,files,False)]
    valid = rows('evidence',files,True)
    archive = dict(x=np.stack([clock.features(r[2],r[3]) for r in train]),
                   activity=np.stack([r[4] for r in train]))
    grid = {str(n):score(valid,dict(archive,neighbors=n)) for n in (8,24,64)}
    archive['neighbors'] = np.array(int(max(grid,key=lambda k:grid[k]['optimized']['coverage'])))
    held = score(rows('carry',files,True),archive)
    root = clock.ROOT
    path = root/'clock.npz'
    if publish:
        root.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as f:
            np.savez_compressed(f,**archive)
    with np.load(path) as saved:
        for k,v in archive.items():
            np.testing.assert_allclose(v,saved[k],rtol=0.,atol=1.e-10)
    report = dict(files=files,train=len(train),validation=grid,neighbors=int(archive['neighbors']),
                  weights=digest(path),historical=held)
    if publish:
        save(root/'fit.json',report)
    else:
        compare(report,read(root/'fit.json'),'V170 camera schedule')
    print(len(train),report['neighbors'],held)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--publish',action='store_true')
    train(**vars(p.parse_args()))
