"""Estimate first post-probe lateral displacement risk before dispatching the arm."""
from argparse import ArgumentParser
import hashlib

import numpy as np

from bound_lab.travel import fit
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from . import robot

FIELDS = ('bias','max','tail','spread','sigma','length','offset','near_sweep','close_goal',
          'lever_x_length','mu','mass','moved','miss','goal_side','response','move_neighbor')
THRESHOLD = .20


def features(pool,state,origin,goal,mu,mass):
    """Use only information available after the solver, before the first command."""
    cmd = np.asarray([f['commands'][0] for f in pool])
    start = cmd[:,:2]
    d = cmd[:,2:4]-start
    length = np.linalg.norm(d,axis=1)
    axis = d/length.clip(min=.001)[:,None]
    rel = state[1:,:2]-state[0,:2]
    side = np.column_stack((-axis[:,1],axis[:,0]))
    lever = ((start-state[0,:2])*side).sum(1)
    forward = np.maximum(0.,length-.022)
    closest = np.clip(axis@rel.T,0.,forward[:,None])
    near = np.linalg.norm(rel[None]-closest[:,:,None]*axis[:,None],axis=2).min(1)
    peak = np.array([np.asarray(f['raw_peaks_mm'])[:,0] for f in pool])/20.
    shift = np.linalg.norm(state[1:,:2]-origin[1:,:2],axis=1).max()
    response = np.linalg.norm(state[0,:2]-origin[0,:2])
    near_goal = np.linalg.norm(state[1:,:2]-goal,axis=1).min()
    miss = np.linalg.norm(state[0,:2]-goal)
    one = np.ones(len(pool))
    spread = np.ptp(peak,axis=1)
    drift = (axis@(goal-state[0,:2]))/max(miss,.001)
    feature = np.column_stack((one,peak.max(1),np.sort(peak,axis=1)[:,-2:].mean(1),
            spread,np.array([f['sigma_mm'] for f in pool])/10.,forward/.1,
            abs(lever)/.03,(.085-near)/.04,one*(.060-near_goal)/.02,
            abs(lever)*forward/.003,one*(mu-.3)/.2,one*(mass-.22)/.1,
            one*shift/.02,one*miss/.1,drift,one*response/.04,
            np.array([bool(f['body']) for f in pool],float)))
    if not np.isfinite(feature).all():
        raise ValueError('Unusable online features')
    return feature.clip(-3.,3.)


def load(path=robot.SAFETY):
    with np.load(path,allow_pickle=False) as z:
        w = z['weights']
        if list(z['fields'])!=list(FIELDS) or w.shape!=(len(FIELDS),) or not np.isfinite(w).all():
            raise ValueError('Incompatible V85 classifier')
        return w


def predict(w,*args):
    return 1./(1.+np.exp(-(features(*args)@w).clip(-35.,35.)))


def rows():
    """Both arms of each older match stay on the same side of the split."""
    source = hashlib.sha256()
    data,keys = [],[]
    for cohort in (robot.v60, robot.v64, robot.v68, robot.v72, robot.v76, robot.v80, robot.v84):
        for s in robot.FAMILIES:
            folder = cohort.ROOT/'paired'/s
            for file in sorted(folder.glob('*.json')):
                if not file.stem.startswith(('full-','v46-')):
                    continue
                poses = file.with_suffix('.npz')
                log = read(file)
                if len(log['actions'])<2:
                    continue
                p = log['plans'][1]
                h = p['horizon']
                leader = h['finalists'][h['selected']]
                with np.load(poses,allow_pickle=False) as z:
                    tic,obs,truth = z['ticks'],z['observed'],z['state']
                    np.testing.assert_allclose(z['actions'][1],leader['commands'][0],rtol=0.,atol=1.e-9)
                    x = features([leader],obs[1],obs[0],z['goal'],p['estimated_friction'],p['estimated_mass'])[0]
                peak = np.linalg.norm(truth[tic[1]:tic[2]+1,1:,:2].astype(float)-truth[0,1:,:2],axis=2).max()
                data.append([*x,float(peak>.020),float(cohort is not robot.v84)])
                keys.append('/'.join([cohort.ROOT.name,s,file.stem]))
                for f in (file,poses):
                    source.update(bytes.fromhex(digest(f)))
    return np.array(data),keys,source.hexdigest()


def audit(publish=False):
    dest = robot.SAFETY
    log = dest.with_name('fit.json')
    data,keys,fingerprint = rows()
    weights,stats = fit(data)
    result = dict(**stats,threshold=THRESHOLD,source=fingerprint,fields=list(FIELDS),
                  holdout='V84',rows=len(keys))
    if publish:
        if dest.exists() or log.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(exist_ok=True,parents=True)
        np.savez(dest,weights=weights,fields=FIELDS)
        save(log,dict(**result,checkpoint=digest(dest)))
    else:
        compare(dict(**result,checkpoint=digest(dest)),read(log),'Second push classifier')
        np.testing.assert_allclose(weights,load(),atol=1.e-9,rtol=0.)
    print(stats,weights)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
