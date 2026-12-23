"""Rebuild training windows with no intermediate observations in the nominal forecast."""
from argparse import ArgumentParser
from scipy.spatial.transform import Rotation
import numpy as np

from fidelity_lab.native import Verifier
from fork_lab.score_rollout import project
from fork_lab import rotation
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from reach_lab.robot import V33_WEIGHTS
from terminal_lab import planner
from unified_lab.arm_score import _scan
from . import robot

DIR = robot.WORLD.parent


def examples(stem,layout,cache):
    plans = read(stem.with_suffix('.json'))['plans']
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        t,u,s,hand,goal = (z[k] for k in ('ticks','actions','observed','paddle','goal'))
        frames = z['state'].astype(float)
        truth = frames[t,:,:7]
        # Supervise world-frame momentum at peak angular speed in each stroke.
        tiles = np.pad(layout[0],((0,0),(0,1)))
        inertia = np.asarray(read(stem.with_suffix('.json'))['properties']['inertias_kg_m2'][0]).reshape(3,3)
        angular = []
        for lo,hi in zip(t,t[1:]):
            window = frames[lo:hi,0]
            row = window[np.linalg.norm(window[:,10:13],axis=1).argmax()]
            R = Rotation.from_quat(row[3:7]).as_matrix()
            angular.append((R@inertia@R.T@row[10:13]))
        scan = np.pad(layout[0],((0,7-len(tiles)),(0,0)))
    for k in range(1,len(u)):
        a = plans[k]
        h = a['horizon']
        f = h['finalists'][h['selected']]
        np.testing.assert_array_equal(u[k],f['commands'][0])
        mu,mass = a['estimated_friction'],a['estimated_mass']
        impulse = float(hand[t[k-1]:t[k]].sum(dtype=np.float64))
        prior,_,_,_ = project(cache,layout,s[k],s[0],goal,u[k:],a['hypotheses'],mu,mass,impulse,f['body'])
        def pad(p):
            return np.concatenate((p,np.repeat(p[-1:],4-len(p),axis=0)))
        yield dict(obs=s[k],commands=pad(u[k:]),guide=pad(prior),actual=pad(truth[k+1:]),
                   momentum=pad(np.array(angular[k:])),tiles=scan,count=len(tiles),props=[mu,mass,impulse],h=len(u)-k)


def build(publish=False):
    dst,log = DIR/'windows.npz',DIR/'windows.json'
    if publish and (dst.exists() or log.exists()):
        raise FileExistsError(dst)
    rows,hashes = [],{}
    cache = planner.load_models(robot.TERMINAL)[2]
    cache.update(rotation=rotation.load(),engine=Verifier(V33_WEIGHTS,workers=3))
    try:
        for archive in ('terminal','budget','clearance','fork','cycle'):
            n,cut = (54,46) if archive=='terminal' else (27,22)
            for split in robot.FAMILIES[:2 if n==54 else 4]:
                folder = robot.ROOT.parent/archive/'paired'/split
                meta = read(folder/'manifest.json')
                layout = _scan(folder/'scan.npz',meta['scan_sha256'])[2]
                for i in range(n):
                    stem = folder/f'full-{i:03d}'
                    for ext in ('.npz','.json'):
                        f = stem.with_suffix(ext)
                        hashes[f.relative_to(robot.ROOT.parent).as_posix()] = digest(f)
                    for item in examples(stem,layout,cache):
                        rows.append(dict(**item,train=i<cut,key=f'{archive}/{split}/{i:03d}'))
                print(archive,split,len(rows),flush=True)
    finally:
        cache['engine'].close()
    data = {k:np.array([r[k] for r in rows]) for k in rows[0]}
    counts = {group:[int(np.sum(mask & (data['h']>=h))) for h in range(1,5)]
              for group,mask in [('train',data['train']),('hold',~data['train'])]}
    if publish:
        DIR.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(dst,**data)
        save(log,dict(counts=counts,files=hashes,windows=digest(dst)))
    else:
        compare(dict(counts=counts,files=hashes,windows=digest(dst)),read(log),'origin')
        with np.load(dst,allow_pickle=False) as z:
            for k,v in data.items():
                if v.dtype.kind=='f':
                    np.testing.assert_allclose(v,z[k],rtol=0.,atol=1.e-7)
                else:
                    np.testing.assert_array_equal(v,z[k])
    print(counts)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    build(**vars(cli.parse_args()))
