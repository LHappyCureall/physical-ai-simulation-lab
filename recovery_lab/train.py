"""V88. Learn from paired pre-stop interventions with separate third and fourth push costs."""
from argparse import ArgumentParser
from dataclasses import dataclass

import numpy as np

from budget_lab import train as base
from clearance_lab import train as critic
from cycle_lab import train as paired
from bound_lab import train as prior
from fork_lab import train as archive
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import branch, learn, robot


DEST = robot.MODEL.parent
# Marginal learned cost coefficients in stage_lab.planner.adjust, in millimeters.
SCALE = {2:np.array([.30*6., .58*.65, 2.]), 3:np.array([.30*14., .58*1.15, 9.])}
PAIR_MARGIN = .0005
BOUNDS = np.array([.70, 3., .5])
TEMPERATURE = 6.
RATE = .00035
STEPS = 160
DIRECT = 2.


@dataclass
class Panel:
    """All feasible queues enter centering. Only physically replayed arms earn a reward."""
    x: np.ndarray
    fixed: np.ndarray
    arms: tuple
    reward: np.ndarray
    stroke: int


def benefit(scores,stroke):
    centered = scores-scores.mean(0)
    return np.clip(centered,-BOUNDS,BOUNDS)@SCALE[stroke], centered


def make_panel(source, pool, a, b):
    valid = [f for f in pool if f['feasible']]
    x = a.x
    if not np.array_equal(x,b.x) or len(x)!=len(valid) or a.selected==b.selected:
        raise ValueError('Different states or repeated action')
    scores = learn.predict(source,x)
    original = [[f[k] for k in ('value','logit','reach')] for f in valid]
    np.testing.assert_allclose(scores,original,atol=1.e-6,rtol=1.e-6)
    credit,_ = benefit(scores,a.stroke)
    # Drop only the three trainable contributions. A neighbor's hand cost stays fixed.
    fixed = np.array([f['cost_m']*1000. for f in valid])+credit
    if valid[a.selected]['commands'][0]==valid[b.selected]['commands'][0]:
        raise ValueError('Identical first commands')
    return Panel(x,fixed,(a.selected,b.selected),np.array([a.target,b.target]),a.stroke)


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
        credit,centered = benefit(out[sl],item.stroke)
        score = credit-item.fixed
        p = learn.sigmoid((score[a]-score[b])/TEMPERATURE)
        diff = item.reward[0]-item.reward[1]
        loss -= item.reward[1]+p*diff
        # Derivatives of clip vanish outside its interval. Mean subtraction
        # sends gradients even to unexecuted competitors in a decision pool.
        slope = -p*(1.-p)*diff/TEMPERATURE
        d[sl][a] = slope*SCALE[item.stroke]
        d[sl][b] = -slope*SCALE[item.stroke]
        d[sl] *= abs(centered)<BOUNDS
        d[sl] -= d[sl].mean(0)
    d[:,2] *= out[:,2]*(1.-out[:,2])
    d /= len(panels)
    dh = (d@net['v'].T)*(1.-h**2)
    return float(loss/len(panels)), dict(w=x.T@dh,b=dh.sum(0),v=h.T@d,c=d.sum(0))


def historical():
    """Rebuild V83 replay exactly, then add V84 episodes with a fresh retention split."""
    _,files,replay,held,pairs,details,v80,held80,old,_ = prior.prepare()
    previous = read(robot.SEED.parent/'training.json')
    if previous['inputs']!=files or previous['hashes']['weights']!=digest(robot.SEED):
        raise ValueError('Changed V83 replay or checkpoint')
    replay += v80+[r for pair in old for r in pair]
    pairs += old
    fresh,latest = [],[]
    verified = read(robot.v84.ROOT/'scores/sources.json')
    for s in robot.FAMILIES:
        for i in range(archive.N):
            stem = branch.source(s,i)
            rows,ok,_ = base.read_trial(stem,files)
            key = stem.relative_to(robot.ROOT.parent).as_posix()
            for ext,sha in zip(('.npz','.json'),files[key],strict=True):
                if verified[stem.relative_to(robot.v84.ROOT).as_posix()+ext]!=sha:
                    raise ValueError('Changed V84 deployment')
            (fresh if i<archive.CUT else latest).extend(critic.label(r,ok) for r in rows)
    if {r.key for r in replay+fresh} & {r.key for r in held+held80+latest}:
        raise ValueError('Unexpected retention layout')
    details.update(teacher=digest(robot.SEED),teacher_report=digest(robot.SEED.parent/'training.json'))
    return learn.load(robot.SEED),files,replay,dict(history=held,v80=held80,v84=latest),pairs,details,fresh


def prepare():
    source,files,replay,held,pairs,details,fresh = historical()
    root = robot.ROOT/'branches'
    verified = read(root/'scores.json')
    outcomes = read(root/'returns.json')
    if outcomes['scores_sha256']!=digest(root/'scores.json'):
        raise ValueError('Changed physical audit')
    labels = {(r['split'],r['case']):r for r in outcomes['cases']}
    parents = {(r.key,r.stroke):r for r in fresh}
    new,panels = [],[]
    for s in branch.DESIGN:
        design = branch.schedule(s)
        if read(root/s/'schedule.json')!=design:
            raise ValueError('Unexpected branch schedule')
        for spec in design['cases']:
            i,k = spec['case'],spec['fork_index']
            stem = branch.source(s,i)
            parent = parents[stem.relative_to(robot.ROOT.parent).as_posix(),k]
            if parent.success or i>=archive.CUT:
                raise ValueError('Invalid training restart')
            pool = read(stem.with_suffix('.json'))['plans'][k]['horizon']['finalists']
            eligible = [j for j,p in enumerate(pool) if p['feasible']]
            arms = []
            for mode,index in zip(branch.MODES,('selected','alternative'),strict=True):
                path = root/s/f'{mode}-{i:03d}'
                record = read(path.with_suffix('.json'))
                if record['fork_index']!=k or record['plans'][k]['horizon']['finalists']!=pool:
                    raise ValueError('Changed proposal or intervention index')
                (row,),ok,breach = base.read_trial(path,files,fork=True)
                expected = labels[s,i][mode]
                if (eligible[row.selected],row.target,ok,breach)!=(
                        spec[index],expected['realized'],expected['success'],expected['breach']):
                    raise ValueError('Action and return disagree')
                for ext,sha in zip(('.npz','.json'),files[row.key],strict=True):
                    if verified['sources'][path.relative_to(root).as_posix()+ext]!=sha:
                        raise ValueError('Changed physical intervention')
                # Both interventions were selected from the same pre-restoration observation.
                row.x = parent.x
                arms.append(critic.label(row,ok))
            new.append(tuple(arms))
            panels.append(make_panel(source,pool,*arms))
    if len(new)!=verified['summary']['pairs'] or len(new)!=len(labels):
        raise ValueError('Incomplete physical panel')
    details.update(physical=digest(root/'scores.json'),returns=digest(root/'returns.json'))
    return source,files,replay,held,pairs,details,fresh,new,panels


def fit(source,replay,fresh,pairs,new,panels,*,seed,direct=True):
    """Identical Adam batches for both fits. Only the direct MPC derivative is ablated."""
    net = {k:v.copy() for k,v in source.items()}
    m,v = [{k:np.zeros_like(z) for k,z in net.items()} for _ in range(2)]
    rng = np.random.default_rng(seed)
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


def quality(net,held,pairs,new,panels):
    return dict(**{name:critic.assessment(net,rows) for name,rows in held.items()},
                old_return=paired.pair_return(net,pairs),new_return=paired.pair_return(net,new),
                expected_return=-reward_loss(net,panels)[0],preferences=critic.preferences(net,new))


def rollback(before,after):
    veto = [group+'.'+k for group in ('history','v80','v84')
            for k in critic.rollback(before[group],after[group])]
    for k,margin in (('old_return',PAIR_MARGIN),('expected_return',0.)):
        if not np.isfinite([after[k],before[k]]).all():
            raise ValueError('Nonfinite paired reward')
        if after[k]<before[k]-margin:
            veto.append(k)
    return veto


def run(publish=False):
    if publish and DEST.exists():
        raise FileExistsError(DEST)
    source,files,replay,held,pairs,details,fresh,new,panels = prepare()
    checkpoints,rounds = {},[]
    original = source
    for step,families in enumerate((robot.FAMILIES[:2],robot.FAMILIES),1):
        n = sum(len(branch.DESIGN[s]) for s in families)
        subset = [r for r in fresh if r.key.split('/')[2] in families]
        def metrics(net):
            return quality(net,held,pairs,new[:n],panels[:n])
        before = metrics(source)
        data = source,replay,subset,pairs,new[:n],panels[:n]
        candidate,trace = fit(*data,seed=88070+step)
        control,baseline = fit(*data,seed=88070+step,direct=False)
        after,ablated = metrics(candidate),metrics(control)
        veto = rollback(before,after)
        source = source if veto else candidate
        rounds.append(dict(stage=step,families=list(families),recent=len(subset),pairs=n,
                           trace=trace,control_trace=baseline,before=before,candidate=after,
                           control=ablated,control_rollback=rollback(before,ablated),rollback=veto,
                           deployed=metrics(source)))
        prefix = 'first_' if step==1 else ''
        for key,net in (('candidate',candidate),('control',control),('weights',source)):
            checkpoints[prefix+key] = net
    report = dict(inputs=files,details=details,gamma=base.GAMMA,retention_limits=critic.LIMITS,
                  settings=dict(temperature_mm=TEMPERATURE,scale_mm={str(s):v.tolist() for s,v in SCALE.items()},
                                clips=BOUNDS.tolist(),multiplier=DIRECT,steps=STEPS,rate=RATE,
                                historical_pair_slack=PAIR_MARGIN),
                  replay=len(replay),historical_pairs=len(pairs),recent=len(fresh),recent_arms=2*len(new),
                  rounds=rounds,before=metrics(original),deployed=metrics(source),hashes={})
    if publish:
        DEST.mkdir(parents=True)
    for key,net in checkpoints.items():
        path = DEST/(key+'.npz')
        if publish:
            np.savez_compressed(path,**net)
        for k,z in learn.load(path).items():
            np.testing.assert_allclose(z,net[k],rtol=1.e-6,atol=1.e-8)
        report['hashes'][key] = digest(path)
    if publish:
        save(DEST/'training.json',report)
    else:
        compare(report,read(DEST/'training.json'),'V88 policy')
    print('V88 retention vetoes',[r['rollback'] for r in rounds],'deployed',report['deployed'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
