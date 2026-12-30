"""Fit the V141 visual guard on archived RGB-D trajectories, with no V144 files."""
from argparse import ArgumentParser
import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import stop

ROOT = stop.ROOT
ARCHIVE = ROOT.parents[1]


def samples(file):
    with np.load(file,allow_pickle=False) as a:
        state,ticks,servo,obs,cmds,phase,frames = (a[k] for k in (
            'state','ticks','servo_ticks','observed','actions','phase','servo_pose'))
    xy = state[:,1:,:2].astype(float)
    drift = np.linalg.norm(xy-xy[0],axis=2)*1000.
    for k,cmd in enumerate(cmds):
        if not k or not np.isfinite(obs[k]).all():
            continue
        lo,hi = map(int,ticks[k:k+2])
        t = lo+int(np.flatnonzero(phase[lo:hi]==2)[0])
        end = int(240.*cmd[4])
        if drift[:t+1].max()>20.:
            continue
        crossing = np.flatnonzero(drift[t:hi+1].max(1)>20.)
        first = int(crossing[0]) if len(crossing) else None
        ob = stop.Observer()
        rows = []
        for j in np.flatnonzero((servo>=t)&(servo<t+end)):
            r = int(servo[j])-t
            x,_ = ob.update(frames[j],obs[k],obs[0],cmd,r)
            if r<.40*end or first is not None and r>=first:
                continue
            y = drift[t+r:min(t+r+21,hi+1)].max(0)
            rows.append((r,x,y))
        yield first,rows


def archive(name,files):
    rows = []
    for family in ('low','high','west','east'):
        path = ARCHIVE/name/'paired'/family
        for i in range(27):
            f = path/f'full-{i:03d}.npz'
            files[f.relative_to(ARCHIVE).as_posix()] = digest(f)
            rows.extend(samples(f))
    return rows


def fit(rows):
    xy = [(x,y) for _,events in rows for _,x,y in events]
    x,y = map(np.concatenate,zip(*xy))
    # Penalize missed growth close to the boundary and damp ill-conditioned terms.
    w = 1.+3.*(y>=16.)
    b = np.minimum(25.,np.maximum(0.,y-x[:,1]))
    return np.linalg.solve(x.T@(w[:,None]*x)+25.*np.eye(x.shape[1]),x.T@(w*b))


def score(rows,net):
    misses,leads,fp,errors = 0,[],0,[]
    for first,events in rows:
        alarm = None
        for r,x,y in events:
            p = stop.predict(net,x)
            errors.extend(abs(p-y))
            if alarm is None and max(p)>=stop.LIMIT-.75 and (x[:,2].max()>=.8 or max(x[:,1])>=19.):
                alarm = r
        if first is not None:
            if alarm is None:
                misses += 1
            else:
                leads.append(first-alarm)
        elif alarm is not None:
            fp += 1
    return dict(strokes=len(rows),crossings=misses+len(leads),early=len(leads),false_alarms=fp,
                lead_ticks=leads,neighbor_samples=len(errors),mae_mm=float(np.mean(errors)))


def train(publish=False):
    path = ROOT/'fit.json'
    files = {}
    training = archive('focus',files)+archive('pivot',files)
    net = fit(training)
    stats = dict(training=score(training,net),development=score(archive('phase',files),net))
    if publish:
        if path.exists() or stop.WEIGHTS.exists():
            raise FileExistsError(path)
        ROOT.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(stop.WEIGHTS,coef=net)
    np.testing.assert_allclose(stop.load(),net,atol=1.e-9,rtol=0.)
    result = dict(**stats,files=files,weights=digest(stop.WEIGHTS))
    if publish:
        save(path,result)
    else:
        compare(result,read(path),'Visual drift guard')
    print(stats)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    train(**vars(cli.parse_args()))
