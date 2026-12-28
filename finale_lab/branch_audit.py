"""V118 paired-prefix audit. Compare the launch poses before observing the fourth result."""
from argparse import ArgumentParser
from itertools import combinations

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from . import robot,branches,tip

POSITION_MM = 2.
ROTATION_DEG = 5.


def gaps(states):
    dx,angle = 0.,0.
    for a,b in combinations(states,2):
        y = np.linalg.norm(a[:,:3]-b[:,:3],axis=1).max()
        q,u = a[:,3:7],b[:,3:7]
        v = np.abs((q*u).sum(1))/(np.linalg.norm(q,axis=1)*np.linalg.norm(u,axis=1))
        if not np.isfinite(v).all() or not np.isfinite(y):
            raise ValueError('Invalid prefix state')
        dx = max(dx,1000*y)
        angle = max(angle,np.degrees(2*np.arccos(v.clip(0.,1.))).max())
    return float(dx),float(angle)


def sample(stem,expected,side):
    i,j,sha,prefix = expected
    log = read(stem.with_suffix('.json'))
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        actions,ticks,states,goal = (z[k] for k in ('actions','ticks','state','goal'))
    if (len(actions) not in (4,5) or len(ticks)!=len(actions)+1 or ticks[-1]!=len(states)-1
            or (np.diff(ticks)<=0).any() or not np.isfinite(states).all()):
        raise ValueError('Incomplete branch')
    h = prefix[3]['horizon']
    pick = j if side=='swap' else h['selected']
    chosen = h['finalists'][pick]
    cmds = [p['commands'][0] for p in prefix[:3]]+[chosen['commands'][0]]
    if (not chosen['feasible'] or log['plans'][3]['horizon']['selected']!=pick
            or not np.allclose(actions[:4],cmds,atol=1.e-8,rtol=0.)
            or not np.allclose(log['actions'],actions,atol=1.e-8,rtol=0.)):
        raise ValueError('Changed prefix or wrong intervention')
    start = states[ticks[3]].astype(float)
    peers = states[:,1:,:2].astype(float)
    peak = float(1000*np.linalg.norm(peers-peers[0],axis=-1).max())
    miss = float(1000*np.linalg.norm(states[-1,0,:2].astype(float)-goal))
    tilt = float(tip.inclination(states[:, :,3:7].astype(float)).max())
    return start,dict(selected=pick,strokes=len(actions),miss_mm=miss,peak_mm=peak,tilt_deg=tilt,
                      success=miss<=10. and peak<=20.,status=log['status'])


def pair(folder,k,entry):
    split = folder.name
    i,j,_,prefix = entry
    src = robot.v116.ROOT/'paired'/split/f'full-{i:03d}'
    with np.load(src.with_suffix('.npz'),allow_pickle=False) as z:
        source = z['state'][z['ticks'][3]].astype(float)
    states,results = [source],{}
    for side in branches.MODES:
        stem = folder/f'{side}-{k:03d}'
        log = read(stem.with_suffix('.json'))
        if (log['split'],log['case'],log['mode'])!=(split,k,side):
            raise ValueError('Mislabeled execution')
        state,results[side] = sample(stem,entry,side)
        states.append(state)
    mm,deg = gaps(states)
    h = prefix[3]['horizon']
    commands = np.array([h['finalists'][idx]['commands'][0] for idx in (h['selected'],j)])
    delta = float(1000*np.max(np.abs(commands[0,:4]-commands[1,:4])))
    return dict(split=split,case=k,source=i,translation_mm=mm,rotation_deg=deg,
                between_replays=list(gaps(states[1:])),change_mm=delta,
                eligible=mm<=POSITION_MM and deg<=ROTATION_DEG,**results)


def run(root,publish=False):
    rows,files = [],{}
    for split in robot.FAMILIES:
        folder = root/split
        roster = branches.schedule(split)
        manifest = read(folder/'manifest.json')
        names = [f'{m}-{k:03d}' for k in range(len(roster)) for m in branches.MODES]
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                or manifest['recordings']!=names or manifest['sources']!=[r[0] for r in roster]
                or manifest['swaps']!=[r[1] for r in roster]
                or manifest['source_sha256']!=[r[2] for r in roster]):
            raise ValueError('Mismatched intervention roster')
        for f in sorted(folder.iterdir()):
            if f.suffix in ('.npz','.json'):
                files[f.relative_to(root).as_posix()] = digest(f)
        rows.extend(pair(folder,k,r) for k,r in enumerate(roster))
    eligible = [r for r in rows if r['eligible']]
    scores = {side:sum(x[side]['success'] for x in eligible) for side in branches.MODES}
    report = dict(translation_mm=POSITION_MM,rotation_deg=ROTATION_DEG,pairs=len(rows),
                  retained=len(eligible),successes=scores,rows=rows,files=files)
    if publish:
        if (root/'audit.json').exists():
            raise FileExistsError('Audit already exists')
        save(root/'audit.json',report)
    else:
        compare(report,read(root/'audit.json'),'Branch audit')
    print(len(rows),len(eligible),scores)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(robot.ROOT/'branches',**vars(cli.parse_args()))
