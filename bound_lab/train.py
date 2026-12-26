"""V83. Optimize expected execution return through the bounded learned MPC costs."""
from argparse import ArgumentParser
from dataclasses import dataclass

import numpy as np

from budget_lab import train as base
from clearance_lab import train as critic
from cycle_lab import train as paired
from drive_lab import train as v79
from fork_lab import train as archive
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import branch, learn, robot


DEST = robot.MODEL.parent
# Fourth-push coefficients in stage_lab.planner.adjust (millimeters).
SCALE = np.array([.30*14., .58*1.15, 9.])
BOUNDS = np.array([.70, 3., .5])
TEMPERATURE = 6.
RATE = .0004
STEPS = 240
DIRECT = 1.75


@dataclass
class Panel:
    """All feasible queues enter centering. Only physically replayed arms earn a reward."""
    x: np.ndarray
    fixed: np.ndarray
    arms: tuple
    reward: np.ndarray


def benefit(scores):
    centered = scores-scores.mean(0)
    return np.clip(centered,-BOUNDS,BOUNDS)@SCALE, centered


def make_panel(source, pool, a, b):
    valid = [f for f in pool if f['feasible']]
    x = a.x
    if not np.array_equal(x,b.x) or len(x)!=len(valid) or a.selected==b.selected:
        raise ValueError('Different states or repeated action')
    scores = learn.predict(source,x)
    original = [[f[k] for k in ('value','logit','reach')] for f in valid]
    np.testing.assert_allclose(scores,original,atol=1.e-6,rtol=1.e-6)
    credit,_ = benefit(scores)
    # Drop only the three trainable contributions. A neighbor's hand cost stays fixed.
    fixed = np.array([f['cost_m']*1000. for f in valid])+credit
    if valid[a.selected]['commands'][0]==valid[b.selected]['commands'][0]:
        raise ValueError('Identical first commands')
    return Panel(x,fixed,(a.selected,b.selected),np.array([a.target,b.target]))


def reward_loss(net, panels):
    """Exact negative expected two-arm return and derivative through centered costs."""
    x = np.vstack([item.x for item in panels])
    h,z = learn.forward(net,x)
    out = z.copy()
    out[:,2] = learn.sigmoid(z[:,2])
    d = np.zeros_like(z)
    loss = 0.
    i = 0
    for item in panels:
        sl = slice(i,i+len(item.x))
        i = sl.stop
        a,b = item.arms
        credit,centered = benefit(out[sl])
        score = credit-item.fixed
        p = learn.sigmoid((score[a]-score[b])/TEMPERATURE)
        diff = item.reward[0]-item.reward[1]
        loss -= item.reward[1]+p*diff
        # Derivatives of clip vanish outside its interval. Mean subtraction
        # sends gradients even to unexecuted competitors in a decision pool.
        slope = -p*(1.-p)*diff/TEMPERATURE
        d[sl][a] = slope*SCALE
        d[sl][b] = -slope*SCALE
        d[sl] *= abs(centered)<BOUNDS
        d[sl] -= d[sl].mean(0)
    d[:,2] *= out[:,2]*(1.-out[:,2])
    d /= len(panels)
    dh = (d@net['v'].T)*(1.-h**2)
    return float(loss/len(panels)), dict(w=x.T@dh,b=dh.sum(0),v=h.T@d,c=d.sum(0))


def historical():
    source = learn.load(robot.SEED)
    files = {}
    replay,held = v79.history(files)
    pairs,details = paired.historical_pairs(files,replay)
    old,details['v71'] = paired.branches(files,replay)
    pairs.extend(old)
    old,details['v79'] = archive.branches(files,replay,root=v79.ROOT,branch=v79.branch)
    pairs.extend(old)
    replay.extend(arm for pair in pairs for arm in pair)
    # Prior acquisition decisions are offline experience once the teacher is frozen.
    for stage in ('round1','round2'):
        rows,_ = v79.exploration(stage,files)
        for r in rows:
            r.behavior = np.empty(0)
        replay.extend(rows)
    fresh,latest = [],[]
    for s in archive.SCENES:
        for i in range(archive.N):
            trial,ok,_ = base.read_trial(branch.source(s,i),files)
            (fresh if i<archive.CUT else latest).extend(critic.label(r,ok) for r in trial)
    if {r.key for r in replay+fresh} & {r.key for r in held+latest}:
        raise ValueError('Retention layouts leaked into training')
    return source,files,replay,held,pairs,details,fresh,latest


def prepare():
    source,files,replay,held,pairs,details,fresh,latest = historical()
    new,details['v83'] = archive.branches(files,fresh,root=robot.ROOT,branch=branch)
    panels = []
    for (a,b),item in zip(new,details['v83'],strict=True):
        stem = branch.source(item['split'],item['case'])
        pool = read(stem.with_suffix('.json'))['plans'][3]['horizon']['finalists']
        panels.append(make_panel(source,pool,a,b))
    scores = robot.ROOT/'branches/scores.json'
    verified = read(scores)
    if len(new)!=verified['summary']['pairs']:
        raise ValueError('Physical branch verification incomplete')
    for pair in new:
        for row in pair:
            key = row.key.split('/branches/')[1]
            for ext,sha in zip(('.npz','.json'),files[row.key],strict=True):
                if verified['sources'][key+ext]!=sha:
                    raise ValueError('Branch inputs changed after physical audit')
    details.update(teacher=digest(robot.SEED),physical=digest(scores))
    return source,files,replay,held,pairs,details,fresh,latest,new,panels


def fit(source,replay,fresh,pairs,new,panels,*,direct=True):
    """Identical Adam batches for both fits. Only the direct MPC derivative is ablated."""
    net = {k:v.copy() for k,v in source.items()}
    m,v = [{k:np.zeros_like(z) for k,z in net.items()} for _ in range(2)]
    rng = np.random.default_rng(83071)
    supplement = fresh+[arm for pair in new for arm in pair]
    def sample(rows,n):
        return [rows[j] for j in rng.integers(len(rows),size=n)]
    trace = []
    for t in range(1,STEPS+1):
        old = sample(replay,48)
        batch = old+sample(supplement,16)
        g = critic.gradient(net,source,batch,[])
        anchor = archive.anchored(net,source,old)
        policy = paired.paired_gradient(net,source,sample(pairs,12)+sample(new,4))
        _,ab = reward_loss(net,panels)
        for k,derivative in g.items():
            derivative += anchor[k]+policy[k]+(DIRECT*ab[k] if direct else 0.)
            m[k] = .9*m[k]+.1*derivative
            v[k] = .999*v[k]+.001*derivative**2
            net[k] -= RATE*(m[k]/(1.-.9**t))/(np.sqrt(v[k]/(1.-.999**t))+1.e-8)
        if t%(STEPS//4)==0:
            trace.append(dict(step=t,replay=critic.assessment(net,replay),
                              recent=critic.assessment(net,fresh),
                              expected_return=-reward_loss(net,panels)[0]))
    return net,trace


def quality(net,held,latest,pairs,new,panels):
    return dict(history=critic.assessment(net,held),v80=critic.assessment(net,latest),
                old_return=paired.pair_return(net,pairs),new_return=paired.pair_return(net,new),
                expected_return=-reward_loss(net,panels)[0],preferences=critic.preferences(net,new))


def rollback(before,after):
    veto = [group+'.'+k for group in ('history','v80')
            for k in critic.rollback(before[group],after[group])]
    for k in ('old_return','expected_return'):
        if not np.isfinite([after[k],before[k]]).all():
            raise ValueError('Nonfinite paired reward')
        if after[k]<before[k]:
            veto.append(k)
    return veto


def run(publish=False):
    if publish and DEST.exists():
        raise FileExistsError(DEST)
    source,files,replay,held,pairs,details,fresh,latest,new,panels = prepare()
    def metrics(net):
        return quality(net,held,latest,pairs,new,panels)
    before = metrics(source)
    data = source,replay,fresh,pairs,new,panels
    candidate,trace = fit(*data)
    control,baseline = fit(*data,direct=False)
    after,ablated = metrics(candidate),metrics(control)
    veto = rollback(before,after)
    retained = source if veto else candidate
    report = dict(inputs=files,details=details,gamma=base.GAMMA,retention_limits=critic.LIMITS,
                  settings=dict(temperature_mm=TEMPERATURE,scale_mm=SCALE.tolist(),
                                clips=BOUNDS.tolist(),multiplier=DIRECT,steps=STEPS,rate=RATE),
                  replay=len(replay),recent=len(fresh),recent_arms=len(new)*2,
                  trace=trace,control_trace=baseline,before=before,candidate=after,
                  control=ablated,control_rollback=rollback(before,ablated),rollback=veto,
                  deployed=metrics(retained),hashes={})
    if publish:
        DEST.mkdir(parents=True)
    for key,net in (('candidate',candidate),('control',control),('weights',retained)):
        path = DEST/(key+'.npz')
        if publish:
            np.savez_compressed(path,**net)
        for k,z in learn.load(path).items():
            np.testing.assert_allclose(z,net[k],rtol=1.e-6,atol=1.e-8)
        report['hashes'][key] = digest(path)
    if publish:
        save(DEST/'training.json',report)
    else:
        compare(report,read(DEST/'training.json'),'V83 policy')
    print('V83 rollback',veto,'deployed',report['deployed'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
