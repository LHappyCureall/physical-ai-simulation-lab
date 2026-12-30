"""V143. Reuse historical decisions and isolate all second-push intervention starts."""
import numpy as np

from object_lab.observations import digest
from pose_lab.audit import read
from phase_lab import contact_data as archive,safe
from . import branches

REPORT = branches.ROOT/'audit.json'
ACTIONS = ('center','short','brake')
HOLDOUT = 4
DISCOUNT = .95


def returns(miss,peak,n):
    if n<1 or n>4 or not np.isfinite([miss,peak]).all():
        raise ValueError('Invalid continuation')
    hit = float(miss<=10. and peak<=20.)
    return DISCOUNT**(n-1)*(hit-.5*min(miss/50.,1.))-.02*n,float(peak>20.)


def roster():
    return {s:branches.schedule(s) for s in archive.FAMILIES}


def source_key(s,i):
    return f'phase/paired/{s}/{i:03d}'


def historic():
    # Reuse the post-probe Monte Carlo labels, including prefix-aware V133 continuations.
    from phase_lab.safe_fit import make_data
    records,files = make_data()
    rows = [(x,g,c,info['group'],'legacy') for x,g,c,_,info in records if info['subset']=='train']
    def track(path):
        files[path.relative_to(archive.ARCHIVE).as_posix()] = digest(path)
        return path
    reserved = {source_key(s,i) for s,indices in roster().items() for i in indices}
    for block in ('paired','ablate','gate'):
        for s in archive.FAMILIES:
            directory = archive.ARCHIVE/'phase'/block/s
            m = read(track(directory/'manifest.json'))
            if m['block']!=block or m['split']!=s or (directory/'complete.txt').read_text().strip()!='OK':
                raise ValueError('Incomplete V140 archive')
            for stem in m['recordings']:
                key = f"phase/{block}/{s}/{int(stem.split('-')[-1]):03d}"
                if key in reserved:
                    continue
                subset = 'replay' if archive.partition(key)=='train' else 'development'
                z,log = archive.read_trace(directory/stem,track)
                xy = z['state'][:,:,:2].astype(float)
                distance = float(np.linalg.norm(xy[-1,0]-z['goal'])*1000.)
                drift = np.linalg.norm(xy[:,1:]-xy[0,1:],axis=2).max(1)*1000.
                for k in range(1,len(z['actions'])):
                    if drift[:z['ticks'][k]+1].max()>20.:
                        continue
                    p = log['plans'][k]
                    action = z['actions'][k]
                    if not np.array_equal(p['commands'][0],action):
                        raise ValueError('Unexpected V140 action')
                    candidate = dict(commands=[action],path=[p['predicted'][0]],body=p['horizon']['body'])
                    x = safe.features(z['observed'][k],z['observed'][0],z['goal'],5-k,
                            p['estimated_friction'],p['estimated_mass'],archive.history(z,k),[candidate])[0]
                    g,c = returns(distance,float(drift.max()),len(z['actions'])-k)
                    rows.append((x,g,c,key,subset))
    if any(r[3] in reserved for r in rows):
        raise ValueError('Restored layout reused in the ordinary sample')
    return rows,files


def forks(receipt):
    scheduled = roster()
    if tuple(branches.OFFSETS)!=ACTIONS or len(receipt['rows'])!=20:
        raise ValueError('Incomplete intervention design')
    seen,groups = set(),[]
    for row in receipt['rows']:
        s,k,i = row['split'],row['case'],row['source']
        if not 0<=k<=HOLDOUT or scheduled[s][k]!=i or (s,i) in seen:
            raise ValueError('Wrong intervention start')
        seen.add((s,i))
        if not row['eligible']:
            continue
        z,log,hashes = branches.source(s,i)
        if row['prefix_tick']!=z['ticks'][1] or row['prefix_peak_mm']>20.:
            raise ValueError('Invalid intervention prefix')
        p = log['plans'][1]
        h = [(z['observed'][0],z['actions'][0],z['observed'][1],log['hand_impulse_Ns'][0])]
        candidates,labels = [],[]
        for name in ACTIONS:
            stem = branches.ROOT/s/f'{name}-{k:03d}'
            for ext in ('.json','.npz'):
                path = stem.with_suffix(ext)
                if digest(path)!=receipt['files'][path.relative_to(branches.ROOT).as_posix()]:
                    raise ValueError('Changed physical fork')
            branch = read(stem.with_suffix('.json'))
            cmd = branches.variant(z['actions'][1],branches.OFFSETS[name])
            if (not row[name]['applied'] or branch['source_hashes']!=hashes or
                    not np.array_equal(cmd,branch['actions'][0]) or len(branch['actions'])+1!=row[name]['strokes']):
                raise ValueError('Unexpected executed intervention')
            candidates.append(dict(commands=[cmd],body=p['horizon']['body'],path=[p['predicted'][0]]))
            labels.append(returns(row[name]['miss_mm'],row[name]['peak_mm'],row[name]['strokes']-1))
        x = safe.features(z['observed'][1],z['observed'][0],z['goal'],4,
                          p['estimated_friction'],p['estimated_mass'],h,candidates)
        groups.append(dict(key=source_key(s,i),case=k,split=s,holdout=k==HOLDOUT,
                           x=x,y=np.array(labels),outcomes=[row[a] for a in ACTIONS]))
    if len(groups)!=receipt['eligible']:
        raise ValueError('Wrong number of complete groups')
    return groups
