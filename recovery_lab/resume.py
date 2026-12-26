"""Re-enable visual control on the retry sweep without changing the benchmark."""
from argparse import ArgumentParser
from copy import deepcopy
import sys

import numpy as np

from budget_lab.branch import advance, history
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import planner, retry, robot

DESIGN = robot.FAMILIES
MODES = ('resume',)


def source(split,case):
    return robot.ROOT/'paired'/split/f'full-{case:03d}'


def schedule(split):
    """Commit the action before restoring physics. Regenerate it from original observations."""
    spec = retry.schedule(robot.ROOT,split,continuation=True)
    cases = []
    for row in spec['rows']:
        if row['commands']:
            cases.append(dict(case=row['case'],fork_index=row['at'],order=list(MODES),
                              hashes=row['hashes'],recovery=row['recovery']))
    return dict(split=split,models=spec['models'],source_scan=spec['source_scan'],cases=cases)


def intervene(plan,mode,spec,start,goal):
    if plan['commands'] or mode!='resume' or not 1<=spec['fork_index']<5:
        raise ValueError('Invalid stop intervention')
    return deepcopy(spec['recovery'])


def run(args):
    from budget_lab import branch_arm
    branch_arm.run(args,branch=sys.modules[__name__],robot=robot,planner=planner,
                   label='V88 retry',origin='V88')


class Replay:
    """Use the original post-push measurement for the prefix, the new frame for visual servo."""
    def __init__(self,k,original,choice):
        self.k,self.original,self.choice = k,original,choice

    def plan(self,pose,goal,remaining,models,layout,mode,history):
        j = len(history)
        if j>=self.k:
            a,b,_,p = history[self.k-1]
            history[self.k-1] = a,b,self.original,p
        if j==self.k:
            advance(models[2],self.choice,j)
            return self.choice
        return planner.plan(pose,goal,remaining,models,layout,'full',history)


def verify(folder,spec,meta,scan,models):
    from budget_lab.branch_score import verify_prefix,legal
    from horizon_lab.score_metrics import measurements
    from object_lab.arm_score import _physical_readback,_hand_impulses
    from pose_lab.arm_score import _evidence
    from refine_lab.replay import episode
    from unified_lab.vision import estimate
    s,i,k = meta['split'],spec['case'],spec['fork_index']
    path = source(s,i)
    original = read(path.with_suffix('.json'))
    name = f'resume-{i:03d}'
    log = read(folder/(name+'.json'))
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as a, np.load(
            folder/(name+'.npz'),allow_pickle=False) as b:
        src,z = dict(a),dict(b)
    if (not k<len(z['actions'])<=5 or log['plans'][:k]!=original['plans'][:k]
            or [log[f] for f in ('case','fork_index','split','mode')]!=[i,k,s,'resume']):
        raise ValueError('Invalid continuation')
    # A stopped arm may never have sampled the servo. Its empty frame list
    # was saved as (0,), while the live continuation now has an image shape.
    # Only restore shape information for arrays with zero original samples.
    if len(src['servo_ticks'])==0:
        for channel in ('rgb','depth','pose','delta'):
            key = 'servo_'+channel
            if src[key].shape==(0,) and z[key].ndim>1:
                src[key] = np.empty_like(z[key][:0])
    restore = verify_prefix(src,z,k,log)
    _evidence(z,log)
    initial,goal,props = robot.protocol('paired')[2](s)[i]
    _physical_readback(meta,log['properties'],props)
    np.testing.assert_array_equal(z['initial'],initial)
    np.testing.assert_array_equal(z['goal'],goal)
    np.testing.assert_array_equal(log['planner_ticks'],z['ticks'][:len(log['plans'])])
    np.testing.assert_allclose(_hand_impulses(z['ticks'],z['paddle']),log['hand_impulse_Ns'],atol=1.e-9)
    obs = estimate(src['rgb'][k],src['depth'][k],*scan,tabletop=True)
    np.testing.assert_allclose(obs,src['observed'][k],atol=1.e-6,rtol=0.)
    for frame in (obs,z['observed'][k]):
        legal(z['actions'][k],0,frame,scan[2])
    cmd = intervene(original['plans'][k],'resume',spec,obs,goal)
    np.testing.assert_allclose(z['actions'][k],cmd['commands'][0],rtol=0.,atol=1.e-8)
    n,frames = episode(folder,name,models,scan,controller=Replay(k,obs,cmd),
                       select_servo=planner.servo.select)
    summary,strokes = measurements(z)
    past = int(np.count_nonzero(z['servo_ticks']<z['ticks'][k]))
    return dict(split=s,case=i,push=k+1,replans=n-k-1,strokes=len(strokes)-k,
                servo_frames=frames-past,reset=restore,after_mm=strokes[k]['miss_mm'],
                final_mm=summary['final_mm'],peak_mm=summary['peak_mm'],success=summary['success'])


def audit(publish=False):
    from unified_lab.arm_score import _scan
    root = robot.ROOT/'resume'
    dest = root/'results.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    models = planner.load_models()
    planner.warmup(models,None,gpu=False)
    cases,files = [],{}
    try:
        for split in DESIGN:
            design = schedule(split)
            folder = root/split
            if not design['cases']:
                if folder.exists():
                    raise ValueError('Unexpected empty split')
                continue
            meta = read(folder/'manifest.json')
            if (folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists():
                raise ValueError('Incomplete retry')
            compare(design,read(folder/'schedule.json'),'Restore design')
            compare(design,{k:meta[k] for k in design},'Manifest')
            scan = _scan(folder/'scan.npz',meta['scan_sha256'])
            for spec in design['cases']:
                cases.append(verify(folder,spec,meta,scan,models))
            for p in folder.iterdir():
                if p.suffix in ('.npz','.json'):
                    files[split+'/'+p.name] = digest(p)
    finally:
        models[2]['engine'].close()
    attempts = read(robot.ROOT/'retry/results.json')['cases']
    if [(c['split'],c['case'],c['push']) for c in cases]!=[
            (c['split'],c['case'],c['push']) for c in attempts if c['executed']]:
        raise ValueError('Retry cohort changed')
    result = dict(attempts=len(attempts),executed=len(cases),successes=sum(c['success'] for c in cases),
                  breaches=sum(c['peak_mm']>20 for c in cases),cases=cases,sources=files)
    if publish:
        save(dest,result)
    else:
        compare(result,read(dest),'Closed-loop restart')
    print({k:v for k,v in result.items() if k!='sources'})


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    audit(**vars(parser.parse_args()))
