"""Reconstruct the V124 High 001 descent from observations available before push 4.

An explanatory historical case. It belongs to the fitting pool. No V128
execution or claim about what a different continuation would do is implied.
"""
from argparse import ArgumentParser

import numpy as np

from guard_lab.release import tilt
from lateral_lab import planner as lateral
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import checkpoint,planner,robot,spin,sweep


def history(log,z,j):
    return [(z['observed'][k],z['actions'][k],z['observed'][k+1],log['hand_impulse_Ns'][k])
            for k in range(j)]


def review(p,obs,layout,goal,cache,past):
    """Keep the archived physically verified candidate set. Only re-evaluate additional costs."""
    pool = p['horizon']['finalists']
    ids = [i for i,f in enumerate(pool) if f['feasible']]
    subset = [pool[i] for i in ids]
    xy = [f['commands'][0][:2] for f in subset]
    gaps = sweep.assess(xy,cache['response128'],obs,layout)
    details = []
    def predict(net,*args):
        return spin.forecast(net,*args,history=past,details=details)
    lateral.rotation(cache,subset,obs,goal,p['estimated_friction'],p['estimated_mass'],
                     past[-1][3],layout,forecast=predict,allow_single=True)
    rows = [None]*len(pool)
    for i,d,g in zip(ids,details,gaps,strict=True):
        r = planner.price(g,d,'full')
        rows[i] = dict(**r,total_m=pool[i]['cost_m']+r['fee_m'])
    return rows


def weights():
    # No GPU rollout or planning here. Only the response correction and angular model.
    from continual_lab import response
    return dict(spin=spin.load(),response128=sweep.load(),guide=response.load(robot.TERMINAL)['full'])


def incident():
    root = robot.v124.ROOT/'paired/high'
    with np.load(root/'scan.npz') as z:
        layout = [z['cells_'+str(i)] for i in range(3)]
    log,data = checkpoint.source('high',1)
    p = log['plans'][3]
    obs = data['observed'][3]
    chosen = p['horizon']['selected']
    cache = weights()
    row = review(p,obs,layout,data['goal'],cache,history(log,data,3))[chosen]
    xy = np.asarray(p['commands'][0][:2])
    vertical = np.array([np.r_[xy,.2],np.r_[xy,.116]])
    straight = 1000.*sweep.gaps(vertical[None],obs,layout)[0]
    track = sweep.paths(xy[None],cache['response128'])[0]
    # Only now inspect measurements. The fourth push had no preflight sensor.
    with np.load(root/'full-001.npz') as z:
        start = int(z['ticks'][3])+156
        a = slice(start,start+97)
        if not (z['phase'][start:start+96]==1).all() or z['phase'][start+96]!=2:
            raise ValueError('Clock does not describe the original descent')
        tcp = z['tcp'][a]
        red = z['state'][a,1].astype(float)
        angle = tilt(red[:,3:7])
        drift = 1000.*np.linalg.norm(red[:,:2]-z['state'][0,1,:2],axis=1)
        impulse = z['paddle'][start:start+96,1]
        contact = int(np.flatnonzero(impulse>1.e-7)[0])+1
    if not (straight[1]>0.>row['gap_mm'][1] and row['tip_block'] and row['sweep_block']):
        raise ValueError('Expected a missed collision under the nominal descent')
    return dict(split='high',case=1,push=4,start=start,clock_hz=240,check=sweep.CHECK,
                contact=contact,cross=int(np.flatnonzero(drift>20.)[0]),
                tip=int(np.flatnonzero(angle>=45.)[0]),advance=96,
                command_xy=xy.tolist(),vertical_mm=straight.tolist(),forecast=row,
                knots=sweep.KNOTS.tolist(),path=track.tolist(),tcp=tcp.tolist(),
                angle=angle.tolist(),drift=drift.tolist(),impulse=impulse.tolist(),
                observed=obs.tolist(),cells=[l.tolist() for l in layout],red=red[:,:7].tolist(),
                hashes={f:digest(root/f) for f in ('scan.npz','full-001.json','full-001.npz')})


def run(publish=False):
    result = incident()
    path = robot.ROOT/'incident.json'
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,result)
    else:
        compare(result,read(path),'Archived approach')
    print(result['vertical_mm'],result['forecast']['gap_mm'],result['forecast']['p45'])
    print('Contact, breach, tip and advance at ticks',
          [result['start']+result[k] for k in ('contact','cross','tip','advance')])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
