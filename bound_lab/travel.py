"""Calibrate V81 drift risk from recorded target strokes, grouped by layout."""
from argparse import ArgumentParser
import hashlib

import numpy as np
from drive_lab import backward as baseline
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from reach_lab import contact
from stage_lab.access import geometry
from . import backward as b,robot


def sample(weights,layout,state,origin,cmd,mu,mass):
    u = cmd[2:4]-cmd[:2]
    length = np.linalg.norm(u)
    axis = (u/length)[None]
    geom = contact.frame(state,layout)
    enter,leave = contact.intervals(geom,cmd[None,:2],axis)
    start = np.where(leave[0,0]>=0.,enter[0,0],np.inf).min()
    drive = np.array([length-start])
    if start<.002 or not .002<=drive[0]<=.125:
        return None
    lever = np.array([(cmd[:2]-state[0,:2])@np.array([-axis[0,1],axis[0,0]])])
    entry = b.encounter(geom,axis)
    pred = baseline.predict(weights,state,axis,lever,drive,mu,mass)
    x = b.features(state,origin,axis,lever,drive,pred,entry,mu,mass)
    return x[0]


def dataset(weights,include_sweep=True):
    rows = []
    sources = hashlib.sha256()
    for exp in (robot.v72,robot.v76,robot.v80):
        for s in robot.FAMILIES:
            folder = exp.ROOT/'paired'/s
            layout = geometry(folder)
            sources.update(bytes.fromhex(digest(folder/'scan.npz')))
            for i in range(exp.BLOCKS['paired'][1]):
                src = folder/f'full-{i:03d}'
                for ext in ('.npz','.json'):
                    sources.update(bytes.fromhex(digest(src.with_suffix(ext))))
                with np.load(src.with_suffix('.npz'),allow_pickle=False) as z:
                    obs,state,ticks,actions = z['observed'],z['state'],z['ticks'],z['actions']
                plans = read(src.with_suffix('.json'))['plans']
                d = np.linalg.norm(state[:,1:,:2].astype(float)-state[0,1:,:2],axis=2)
                for k in range(1,len(actions)):
                    if plans[k]['horizon']['body']!=0:
                        continue
                    x = sample(weights,layout,obs[k],obs[0],actions[k],plans[k]['estimated_friction'],
                               plans[k]['estimated_mass'])
                    if x is None:
                        continue
                    y = float(d[:ticks[k+1]+1].max()>.020)
                    rows.append([*x,y,float(i<22)])
    if include_sweep:
        sweep = robot.v80.ROOT/'sweep'
        outcomes = read(sweep/'results.json')['cases']
        sources.update(bytes.fromhex(digest(sweep/'results.json')))
        for r in outcomes:
            s,i = r['split'],r['case']
            if i>=22:
                raise ValueError('Range panel overlaps holdout')
            src = robot.v80.ROOT/'paired'/s/f'full-{i:03d}'
            layout = geometry(src.parent)
            p = read(src.with_suffix('.json'))['plans'][3]
            with np.load(src.with_suffix('.npz'),allow_pickle=False) as z:
                obs = z['observed']
            for j,t in enumerate(r['trials']):
                path = sweep/s/f'trial-{i:03d}-{j}.npz'
                sources.update(bytes.fromhex(digest(path)))
                with np.load(path,allow_pickle=False) as z:
                    x = sample(weights,layout,obs[3],obs[0],z['cmd'],p['estimated_friction'],p['estimated_mass'])
                if x is None:
                    raise ValueError('Invalid range action')
                rows.append([*x,float(t['breach']),1.])
    return np.array(rows),sources.hexdigest()


def fit(rows):
    x,y,mask = rows[:,:-2],rows[:,-2],rows[:,-1].astype(bool)
    w = np.zeros(x.shape[1])
    ridge = .6*np.eye(len(w))
    ridge[0,0] = .001
    for _ in range(12):
        a = x[mask]
        p = 1./(1.+np.exp(-(a@w).clip(-32.,32.)))
        grad = a.T@(p-y[mask])+ridge@w
        hess = (a.T*(p*(1.-p)))@a+ridge
        w -= np.linalg.solve(hess,grad)
    def stats(k):
        predicted = 1./(1.+np.exp(-(x[k]@w).clip(-32.,32.)))
        sel = predicted<=b.RISK_LIMIT
        return dict(count=int(k.sum()),breaches=int(y[k].sum()),brier=float(np.mean((predicted-y[k])**2)),
                    constant_brier=float(np.mean((y[mask].mean()-y[k])**2)),accepted=int(sel.sum()),
                    missed=int(y[k][sel].sum()),rejected_clean=int((y[k][~sel]==0.).sum()))
    return w,dict(train=stats(mask),hold=stats(~mask))


def run(publish=False,control=False):
    dest = robot.DRIVE
    if control:
        dest = dest.with_name('weights.npz')
    log = dest.parent/('fit.json' if control else 'bound.json')
    beta = baseline.load()
    data,source = dataset(beta,not control)
    w,stats = fit(data)
    result = dict(**stats,source=source,travel=digest(robot.v80.DRIVE),risk_limit=b.RISK_LIMIT)
    if publish:
        if dest.exists() or log.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(exist_ok=True,parents=True)
        np.savez(dest,weights=beta,risk=w)
        save(log,dict(**result,weights=digest(dest)))
    else:
        first,second = b.load(dest)
        np.testing.assert_array_equal(first,beta)
        np.testing.assert_allclose(second,w,rtol=0.,atol=1.e-9)
        compare(dict(**result,weights=digest(dest)),read(log),'V81 fit')
    print(stats)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    parser.add_argument('--control',action='store_true')
    run(**vars(parser.parse_args()))
