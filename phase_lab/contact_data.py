"""V137. Extract decision-time features and synchronized physical targets."""
from hashlib import sha256
from pathlib import Path
import numpy as np

from object_lab.observations import digest
from pose_lab.audit import read

ARCHIVE = Path(__file__).resolve().parents[1]/'reference'
FAMILIES = ('low','high','west','east')
BASES = ('finale','guard','descent','focus','pivot')
TIMES = ('first_third','second_third','push_end','lift_end','settled')
STAGES = ('approach','push','lift','settle')
KEYS = ('state','observed','goal','ticks','phase','actions','paddle')


def partition(group):
    """A historical reset and all its policies and branches share one partition."""
    bucket = int(sha256(('v137/'+group).encode()).hexdigest()[:8],16)%10
    return 'train' if bucket<6 else 'calibration' if bucket<8 else 'development'


def targets(z, j, origin):
    """Share the boundary state between successive phases. Count first crossing once."""
    a,b = map(int,z['ticks'][j:j+2])
    phase = z['phase'][a:b]
    xy = z['state'][a:b+1,:,:2].astype(float)
    push = np.flatnonzero(phase==2)
    if not len(push) or len(push)!=push[-1]-push[0]+1:
        raise ValueError('Missing or interrupted forward motion')
    lift = np.flatnonzero((phase==3)&(np.arange(len(phase))>push[-1]))
    if (not len(lift) or lift[0]!=push[-1]+1 or lift[-1]-lift[0]+1!=len(lift)
            or lift[-1]+1>=len(phase)):
        raise ValueError('Incomplete lift or settling record')
    # Include abandoned approaches before the actual contact in the approach period.
    cuts = [0,push[0],push[-1]+1,lift[-1]+1,len(xy)-1]
    drift = np.linalg.norm(xy[:,1:]-origin[1:,:2],axis=2).max(1)*1000.
    peaks = np.array([drift[i:k+1].max() for i,k in zip(cuts,cuts[1:])])
    samples = [push[0]+(len(push)*i+2)//3 for i in (1,2,3)]+[lift[-1]+1,len(xy)-1]
    displacement = 1000.*(xy[samples]-xy[0])
    crossing = np.flatnonzero(drift>20.)
    event = None
    if len(crossing):
        k = int(crossing[0])
        if k<=push[0]:
            event = 'approach'
        elif k<=samples[1]:
            event = 'early_push'
        elif k<=samples[2]:
            event = 'late_push'
        elif k<=samples[3]:
            event = 'lift'
        else:
            event = 'settle'
    return displacement,peaks,event


def history(z,j):
    prior = []
    for i in range(j):
        a,b = z['ticks'][i:i+2]
        prior.append((z['observed'][i],z['actions'][i],z['observed'][i+1],
                      float(z['paddle'][a:b].sum(dtype=float))))
    return prior


def read_trace(stem,track):
    log = read(track(stem.with_suffix('.json')))
    with np.load(track(stem.with_suffix('.npz')),allow_pickle=False) as src:
        z = {k:src[k] for k in KEYS}
    if (len(z['ticks'])!=len(z['actions'])+1 or len(z['observed'])!=len(z['ticks'])
            or len(z['phase'])+1!=len(z['state']) or not np.array_equal(z['ticks'],log['ticks'])
            or len(z['actions']) and not np.array_equal(z['actions'],log['actions'])):
        raise ValueError('Inconsistent physical recording '+str(stem))
    return z,log


def records():
    """Exclude evaluation assets by construction. Never enumerate arbitrary reference folders."""
    files = {}
    def track(path):
        files[path.relative_to(ARCHIVE).as_posix()] = digest(path)
        return path
    payloads = []
    for base in BASES:
        for block in ('paired','gate','ablate'):
            for s in FAMILIES:
                directory = ARCHIVE/base/block/s
                m = read(track(directory/'manifest.json'))
                if m['block']!=block or m['split']!=s or (directory/'complete.txt').read_text().strip()!='OK':
                    raise ValueError('Unexpected archived panel')
                for stem in m['recordings']:
                    payloads.append((directory/stem,False))
    for s in FAMILIES:
        folder = ARCHIVE/'pivot/branches'/s
        for i in range(6):
            for action in ('center','right','left'):
                payloads.append((folder/f'{action}-{i:03d}',True))

    rows = []
    for stem,branch in payloads:
        z,log = read_trace(stem,track)
        if branch:
            src = ARCHIVE/'focus/paired'/log['split']/f"full-{log['source']:03d}"
            old,_ = read_trace(src,track)
            if (not np.array_equal(z['observed'][0],old['observed'][2]) or
                    not np.array_equal(z['goal'],old['goal'])):
                raise ValueError('Inconsistent branch start')
            group = f"focus/paired/{log['split']}/{log['source']:03d}"
            prefix = history(old,2)
        else:
            old = z
            group = f"{stem.parent.relative_to(ARCHIVE).as_posix()}/{log['case']:03d}"
            prefix = []
        for j in range(0 if branch else 1,len(z['actions'])):
            k = j+len(prefix)
            p = log['plans'][j]
            action = z['actions'][j]
            if not np.array_equal(p['commands'][0],action):
                raise ValueError('Logged action mismatch')
            h = p['horizon']
            candidate = dict(commands=[action],path=[p['predicted'][0]],body=h['body'])
            args = (z['observed'][j],old['observed'][0],z['goal'],5-k,
                    p['estimated_friction'],p['estimated_mass'],prefix+history(z,j),[candidate])
            displacement,peaks,event = targets(z,j,old['state'][0,:,:2].astype(float))
            info = dict(group=group,subset=partition(group),stroke=k+1,
                        source=stem.relative_to(ARCHIVE).as_posix(),event=event,branch=branch)
            rows.append((args,displacement,peaks,info))
    return rows,files
