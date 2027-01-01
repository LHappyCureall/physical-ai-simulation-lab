"""V165. Force the recorded second stroke only for third-push interventions."""
from copy import deepcopy
from time import perf_counter
import json
import numpy as np

from focus_lab.arm import Active, Withdrawn
from evidence_lab import planner
from repeat_lab.prefix import replay_probe
from repeat_lab.reset import verify
from evidence_lab.robot import BUDGET



class Recorded(Active):
    archive = None

    def image(self,rgb,depth,phase):
        if self.archive is None:
            return super().image(rgb,depth,phase)
        i = len(self.frames[phase+'_ticks'])
        if self.archive[phase+'_ticks'][i]!=len(self.frames['phase']):
            raise ValueError('Diverging exposure clock before fork')
        return self.archive[phase+'_pose'][i].copy()

    def splice(self):
        # Physical samples are always generated anew. Replace only the observations
        # which supplied the fixed command, then switch both cameras back to live.
        f,z = self.frames,self.archive
        n = int(z['ticks'][2])
        if f['ticks'][-1]!=n:
            raise ValueError('Third push started at a different time')
        for key in ('tcp','q','state','paddle','contact','phase','command_id','actions','servo_delta'):
            np.testing.assert_array_equal(f[key],z[key][:len(f[key])],err_msg=key)
        for key in ('observed','rgb','depth'):
            f[key][-1] = z[key][2].copy()
        for channel in ('servo','pre','aux'):
            m = int((z[channel+'_ticks']<n).sum())
            if channel!='aux' and len(f[channel+'_ticks'])!=m:
                raise ValueError('Missing exposure')
            for key in f:
                if key.startswith(channel+'_'):
                    f[key] = list(z[key][:m])
        self.archive = None
        return f['observed'][-1]


class Fixed:
    def __init__(self,policy,stream):
        self.policy,self.stream = policy,stream
        self.schedule = policy.schedule
        self.events = policy.events

    def feedback(self,*args):
        idx = len(self.events)
        expected = self.stream['servo_delta'][idx]
        np.testing.assert_allclose(self.policy.feedback(*args),expected,rtol=0.,atol=1.e-8)
        return expected.copy()


def episode(bench,out,split,case,mode,initial,goal,props,models,*,plan,probe,archive):
    name = f'{mode}-{case:03d}'
    mode = 'full' if mode=='twin' else mode
    (f,consensus,*_),snap = probe
    measured,readback = replay_probe(bench,initial,goal,props,snap,f,camera=True)
    trace = Recorded(bench,False,mode)
    trace.archive = archive
    trace.record = bench.side is not None and mode=='full' and case==0
    restored = trace.frames['state'][0]
    np.testing.assert_allclose(restored,f['state'][-1],atol=1.e-5,rtol=0.)
    # Transfer the measured history. All decision and camera feedback after this point is live.
    trace.frames = deepcopy(f)
    if not trace.record:
        trace.frames['studio_ticks'] = []
    trace.frames['restored'] = restored
    for k in snap:
        trace.frames['snap_'+k] = snap[k]
        trace.frames['read_'+k] = readback[k]
    if mode!='v46':
        trace.frames['observed'][1] = consensus.copy()
    first,observed = trace.frames['observed']
    prior = plan(first.copy(),goal.copy(),BUDGET,models,bench.inferred,mode,[])
    cmd = trace.frames['actions'][0]
    np.testing.assert_array_equal(prior['commands'][0],cmd)
    history = [(first.copy(),cmd.copy(),observed.copy(),float(np.sum(f['paddle'],dtype=float)))]
    events = [[]]
    logs,planner_ticks,status = [prior],[0],'budget'
    for k in range(1,BUDGET):
        if not np.isfinite(observed).all():
            status = 'lost pose'
            break
        args = (observed.copy(),goal.copy(),BUDGET-k,models,bench.inferred,mode,list(history))
        decision = plan(*args,last_event=events[-1][-1] if events[-1] else None)
        logs.append(decision)
        start = trace.frames['ticks'][-1]
        planner_ticks.append(start)

        def inspect(pose,tick,q):
            clock = perf_counter()
            withdraw = planner.preflight(decision,pose,tick,*args,tcp=planner.encoder(q))
            decision['planning_ms'] += 1000.*(perf_counter()-clock)
            return withdraw

        trace.check = inspect if 'descent128' in decision else None
        while decision['commands']:
            cmd = np.asarray(decision['commands'][0],dtype=float)
            policy = planner.select_servo(mode,k,decision)
            try:
                if trace.archive is not None:
                    policy = Fixed(policy,trace.archive)
                if policy is not None:
                    trace.controlled(cmd,observed,history[0][0],goal,np.asarray(decision['predicted'][0]),
                                     policy=policy)
                else:
                    trace.stroke(cmd)
                break
            except Withdrawn:
                continue
        else:
            status = 'planner stop'
            break
        events.append(getattr(policy,'events',[]))
        after = trace.measure()
        if trace.archive is not None:
            after = trace.splice()
        impulse = float(np.sum(trace.frames['paddle'][start:],dtype=np.float64))
        history.append((observed.copy(),cmd.copy(),after.copy(),impulse))
        observed = after
    trace.finish()
    z = trace.save(out/f'{name}.npz',initial,goal)
    result = dict(split=split,mode=name.split('-')[0],case=case,readback=verify(snap,readback),status=status,planner_ticks=planner_ticks,shared_probe=True,
                  events=events,plans=logs,actions=z['actions'].tolist(),ticks=z['ticks'].tolist(),
                  hand_impulse_Ns=[row[3] for row in history],properties=measured,
                  paddle_Ns=z['paddle'].sum(0).tolist(),contact_Ns=z['contact'].sum(0).tolist())
    (out/f'{name}.json').write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n',
                                  encoding='utf8',newline='\n')
    distance = np.linalg.norm(z['state'][-1,0,:2]-goal)
    checks = [q for p in logs for q in p.get('descent128',{}).get('checks',[])]
    print(f"[Panda] {name} {status} | {len(history)} strokes | {sum(q['retreat'] for q in checks)} retreats | "
          f"{distance*1000:.2f} mm",flush=True)
    return name
