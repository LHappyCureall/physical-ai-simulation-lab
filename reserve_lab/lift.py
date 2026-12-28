"""V114. Conditional peak growth from the end of the push through separation."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from . import robot

# Buckets use only the forecast rise in neighbor drift, in metres.
EDGES = (.002, .008)


def samples(folder):
    from object_lab.observations import digest
    sources = {}
    rows = []
    for split in robot.FAMILIES:
        files = sorted((folder/'paired'/split).glob('full-*.json'))
        if len(files)!=27:
            raise ValueError('Missing historical episodes')
        for f in files:
            npz = f.with_suffix('.npz')
            for src in (f,npz):
                sources[src.relative_to(robot.ROOT.parent).as_posix()] = digest(src)
            log = json.loads(f.read_text())
            with np.load(npz,allow_pickle=False) as z:
                phase,ticks,pos,obs = (z[k] for k in ('phase','ticks','state','observed'))
            dist = np.linalg.norm(pos[:,1:,:2]-pos[0,1:,:2],axis=-1).max(1)
            for k in range(1,len(ticks)-1):
                h = log['plans'][k]['horizon']
                win = h['finalists'][h['selected']]
                start,stop = ticks[k:k+2]
                idx = np.flatnonzero(phase[start:stop]==3)+start
                if not len(idx) or phase[idx[0]-1]!=2:
                    raise ValueError('Missing push/lift transition')
                prior = np.linalg.norm(obs[k,1:,:2]-obs[0,1:,:2],axis=1).max()
                raw = max(np.asarray(win['raw_peaks_mm'])[:,0])*.001
                end = np.linalg.norm(np.array(win['path'][0])[1:,:2]-obs[0,1:,:2],axis=1).max()
                rise = max(raw,end)-prior
                push = dist[start:idx[0]+1].max()
                lift = dist[idx+1].max()
                nudge = np.linalg.norm(np.asarray(win['path'][0])[0,:2]-obs[k,0,:2])<.002 and rise>.002
                rows.append((int(nudge),rise,max(0.,lift-push),push,lift))
    return np.asarray(rows),sources


def fit(rows):
    bins = np.searchsorted(EDGES,rows[:,1])
    margins = np.zeros((2,3))
    counts = []
    for body in range(2):
        group = rows[:,0]==body
        if group.sum()<12:
            raise ValueError('Missing neighbor supervision')
        prior = np.quantile(rows[group,2],.75)
        for j in range(3):
            target = rows[group & (bins==j),2]
            counts.append(len(target))
            local = np.quantile(target,.75) if len(target) else prior
            # Shrink sparse cells towards the pooled target or obstacle quantile.
            margins[body,j] = (len(target)*local+10*prior)/(len(target)+10)
    return np.maximum.accumulate(margins,axis=1),counts


def train():
    docs,training = {},[]
    for name in ('vector','anchor','rescue'):
        rows,sources = samples(robot.ROOT.parent/name)
        docs.update(sources)
        if name=='rescue':
            weights,_ = fit(np.vstack(training))
            margins = weights[rows[:,0].astype(int),np.searchsorted(EDGES,rows[:,1])]
            diagnostic = dict(samples=len(rows),coverage=float(np.mean(rows[:,2]<=margins)),
                              lift_crossings=int(np.sum((rows[:,3]<=.020)&(rows[:,4]>.020))),
                              p95_extra_mm=float(1000*np.quantile(rows[:,2],.95)))
        training.append(rows)
    net,count = fit(np.vstack(training))
    return dict(count=count,edges_m=EDGES,quantile=.75,margin_m=net.tolist(),
                held_out_v112=diagnostic,sources=docs)


def load(path=robot.LIFT):
    cfg = json.loads(Path(path).read_text())
    m = np.asarray(cfg['margin_m'])
    if (tuple(cfg['edges_m'])!=EDGES or m.shape!=(2,3) or
            not np.all((m>=0.) & (m<.020)) or np.any(np.diff(m)<0)):
        raise ValueError('Invalid lift model')
    return m


def protect(net,state,paths,peaks,origin):
    """Cover every stroke and material lane, without assuming perfect registration.

    Paths: queue, material, stage, body, pose. The corrected endpoint and the
    raw substep peak are both lower bounds. Use a separate reserve for direct
    neighbor movement inferred from predicted motion, including future stages.
    """
    end = np.linalg.norm(paths[:,:,:,1:,:2]-origin[1:,:2],axis=-1).max(-1)
    before = np.empty_like(end)
    before[:,:,0] = np.linalg.norm(state[1:,:2]-origin[1:,:2],axis=1).max()
    before[:,:,1:] = end[:,:,:-1]
    target = paths[:,:,:,0,:2]
    prev = np.empty_like(target)
    prev[:,:,0] = state[0,:2]
    prev[:,:,1:] = target[:,:,:-1]
    bound = np.maximum(end,peaks)
    rise = np.maximum(bound-before,0.)
    nudge = (np.linalg.norm(target-prev,axis=-1)<.002) & (rise>.002)
    extra = net[nudge.astype(int),np.searchsorted(EDGES,rise)]
    # If the previously shifted body does not move, do not spend the residual
    # budget twice. The growth cap is a guard, not a statistical guarantee.
    return bound+np.minimum(extra,.0001+.48*rise)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    result = train()
    if cli.parse_args().publish:
        robot.ROOT.mkdir(exist_ok=True)
        with robot.LIFT.open('x',encoding='utf8',newline='\n') as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write('\n')
    elif json.loads(robot.LIFT.read_text())!=json.loads(json.dumps(result)):
        raise ValueError('Changed lift calibration')
    print({k:v for k,v in result.items() if k!='sources'})
