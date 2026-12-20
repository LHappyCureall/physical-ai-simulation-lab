"""V71 execution-return learning from matched interventions and two exploration rounds."""
from argparse import ArgumentParser

import numpy as np

from budget_lab import train as base
from clearance_lab import train as critic
from fork_lab import train as past
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import learn

ROOT = learn.ROOT
DEST = ROOT/'learning'
STAGES = past.STAGES
PAIR = dict(reward=.55,contrast=.12,teacher=.06)
LIMITS = dict(critic.LIMITS,pair_return=0.)


def history(files):
    """Use full-policy archives only, reserving cases 022–026 in each V68 family."""
    replay,held = past.history(files)
    for s in past.SCENES:
        for case in range(past.N):
            trial,ok,_ = base.read_trial(ROOT.parent/'fork/paired'/s/f'full-{case:03d}',files)
            (replay if case<past.CUT else held).extend(critic.label(r,ok) for r in trial)
    return replay,held


def historical_pairs(files,replay):
    earlier,details = past.past_pairs(files,replay)
    recent,details['v65'] = past.branches(files,replay)
    return earlier+recent,details


def paired_scores(net,pairs):
    x = np.stack([r.x[r.selected] for pair in pairs for r in pair])
    h,z = learn.forward(net,x)
    gap = z[::2]-z[1::2]
    return x,h,gap,learn.sigmoid(gap[:,1])


def pair_return(net,pairs):
    """Expected measured return under a binary policy on the two executed arms."""
    p = paired_scores(net,pairs)[-1]
    ra,rb = np.array([(a.target,b.target) for a,b in pairs]).T
    return float(np.mean(rb+p*(ra-rb)))


def paired_gradient(net,teacher,pairs):
    """Differentiate the observed two-arm reward and relative value targets."""
    x,h,gap,p = paired_scores(net,pairs)
    measured = np.array([a.target-b.target for a,b in pairs])
    slope = np.zeros_like(gap)
    slope[:,0] = PAIR['contrast']*(gap[:,0]-measured).clip(-1.,1.)
    slope[:,1] = -PAIR['reward']*p*(1.-p)*measured
    if teacher is not None:
        ref = paired_scores(teacher,pairs)[2]
        slope += PAIR['teacher']*(gap-ref)
    error = np.empty((len(x),3))
    error[::2] = slope/len(pairs)
    error[1::2] = -error[::2]
    dh = (error@net['v'].T)*(1.-h*h)
    return dict(w=x.T@dh,b=dh.sum(0),v=h.T@error,c=error.sum(0))


def assessment(net,held,pairs):
    return dict(critic.assessment(net,held),pair_return=pair_return(net,pairs))


def rollback(before,after):
    veto = critic.rollback(before,after)
    if not np.isfinite([before['pair_return'],after['pair_return']]).all():
        raise ValueError('Non-finite reward')
    if after['pair_return']<before['pair_return']-LIMITS['pair_return']:
        veto.append('pair_return')
    return veto


def fit(stage,source,replay,fresh,pairs,*,paired=True):
    rng = np.random.default_rng(710071+STAGES.index(stage))
    net = {k:v.copy() for k,v in source.items()}
    mean,square = ({k:np.zeros_like(v) for k,v in net.items()} for _ in range(2))
    steps,lr = (500,.0023) if stage=='seed' else (112,.00022)
    def sample(data,count):
        return [data[i] for i in rng.integers(len(data),size=count)]
    trace = []
    for t in range(1,steps+1):
        old = sample(replay,48 if fresh else 64)
        batch = old+sample(fresh,16) if fresh else old
        arms = sample(pairs,16)
        g = critic.gradient(net,source,batch,[] if paired else arms)
        if paired:
            for k,d in paired_gradient(net,source if fresh else None,arms).items():
                g[k] += d
        if fresh:
            for k,d in past.anchored(net,source,old).items():
                g[k] += d
        for k,d in g.items():
            mean[k] = .9*mean[k]+.1*d
            square[k] = .999*square[k]+.001*d**2
            net[k] -= lr*(mean[k]/(1.-.9**t))/(np.sqrt(square[k]/(1.-.999**t))+1.e-8)
        if t%(steps//4)==0:
            trace.append(dict(step=t,replay=critic.assessment(net,replay),pair_return=pair_return(net,pairs),
                              new=critic.assessment(net,fresh) if fresh else None))
    return net,trace


def branches(files,replay):
    from . import branch
    return past.branches(files,replay,root=ROOT,branch=branch)


def exploration(stage,files):
    from . import robot
    return past.exploration(stage,files,root=ROOT,robot=robot)


def continuation(stage,files,replay,pairs,details):
    previous = STAGES[STAGES.index(stage)-1]
    parent = DEST/previous
    report = read(parent/'training.json')
    incoming = digest(parent/'weights.npz')
    if report['stage']!=previous or report['hashes']['weights']!=incoming:
        raise ValueError('Changed incoming model')
    current,details['v71'] = branches(files,replay)
    pairs.extend(current)
    if previous!='seed':
        earlier,_ = exploration(previous,files)
        for r in earlier:
            r.behavior = np.empty(0)
        replay.extend(earlier)
    if any(files.get(k)!=v for k,v in report['inputs'].items()):
        raise ValueError('Earlier execution data changed')
    fresh,stats = exploration(stage,files)
    details.update(previous=previous,warm_start=incoming,acquisition=stats)
    return learn.load(parent),fresh


def prepare(stage):
    if stage not in STAGES:
        raise ValueError('Unexpected training block')
    files = {}
    replay,held = history(files)
    pairs,details = historical_pairs(files,replay)
    source,fresh = critic.initialize(),[]
    if stage!='seed':
        source,fresh = continuation(stage,files,replay,pairs,details)
    replay.extend(row for pair in pairs for row in pair)
    return source,replay,held,fresh,pairs,details,files


def train(stage,publish=False):
    folder = DEST/stage
    if publish and folder.exists():
        raise FileExistsError(folder)
    source,replay,held,fresh,pairs,details,files = prepare(stage)
    candidate,trace = fit(stage,source,replay,fresh,pairs)
    before,after = [assessment(net,held,pairs) for net in (source,candidate)]
    veto = rollback(before,after) if fresh else []
    kept = source if veto else candidate
    report = dict(stage=stage,inputs=files,details=details,replay=len(replay),fresh=len(fresh),
                  gamma=base.GAMMA,limits=LIMITS,pair=PAIR,anchor=past.ANCHOR,trace=trace,
                  before=before,candidate=after,rollback=veto,deployed=assessment(kept,held,pairs),
                  preferences=critic.preferences(kept,pairs),candidate_preferences=critic.preferences(candidate,pairs),
                  fresh_before=critic.assessment(source,fresh) if fresh else None,
                  fresh_after=critic.assessment(kept,fresh) if fresh else None,hashes={})
    if publish:
        folder.mkdir(parents=True)
    for name,net in [('candidate',candidate),('weights',kept)]:
        path = folder/(name+'.npz')
        if publish:
            np.savez_compressed(path,**net)
        for k,v in learn.load(path).items():
            np.testing.assert_allclose(v,net[k],atol=1.e-7,rtol=1.e-5)
        report['hashes'][name] = digest(path)
    if publish:
        save(folder/'training.json',report)
    else:
        compare(report,read(folder/'training.json'),'V71 training')
    print(stage,len(replay),len(fresh),'rollback',veto,report['deployed'],report['preferences'],flush=True)
    return report


def audit():
    """Independently verify deployment, scores, recorded inputs and action sensitivity."""
    for stage in STAGES:
        source,replay,held,fresh,pairs,details,files = prepare(stage)
        folder = DEST/stage
        report = read(folder/'training.json')
        net = learn.load(folder)
        candidate = learn.load(folder/'candidate.npz')
        before,after = [assessment(m,held,pairs) for m in (source,candidate)]
        veto = rollback(before,after) if fresh else []
        reference = source if veto else candidate
        for key,array in net.items():
            np.testing.assert_array_equal(array,reference[key])
        checks = dict(stage=stage,inputs=files,details=details,replay=len(replay),fresh=len(fresh),
                      gamma=base.GAMMA,limits=LIMITS,pair=PAIR,anchor=past.ANCHOR,
                      hashes={k:digest(folder/(k+'.npz')) for k in ('weights','candidate')},
                      before=before,candidate=after,deployed=assessment(net,held,pairs),rollback=veto,
                      preferences=critic.preferences(net,pairs),candidate_preferences=critic.preferences(candidate,pairs),
                      fresh_before=critic.assessment(source,fresh) if fresh else None,
                      fresh_after=critic.assessment(net,fresh) if fresh else None)
        compare(checks,{k:report[k] for k in checks},stage)
        compare(report['trace'][-1]['replay'],critic.assessment(candidate,replay),'final replay')
        if fresh:
            compare(report['trace'][-1]['new'],critic.assessment(candidate,fresh),'fresh decisions')
            changes = past.greedy_changes(stage,source,net,root=ROOT,extra_terms=('world_cost_m',))
            if veto:
                rejected = past.greedy_changes(stage,source,candidate,root=ROOT,extra_terms=('world_cost_m',))
                print(stage,'rejected model command changes',rejected)
            subset = pairs[-len(details['v71']):]
            print(stage,'command changes',changes,'V71 reward / ranking',
                  [(pair_return(m,subset),critic.preferences(m,subset)) for m in (source,candidate,net)])
        print(stage,'verified',len(files),'recordings, rollback',veto,flush=True)


def control(publish=False):
    """Counterfactual optimizer update. The recorded teachers and trajectories stay frozen."""
    target = DEST/'pair_control.json'
    if publish and target.exists():
        raise FileExistsError(target)
    results = {}
    for stage in STAGES[1:]:
        source,replay,held,fresh,pairs,details,files = prepare(stage)
        path = DEST/stage/'training.json'
        log = read(path)
        compare(files,log['inputs'],'matched control population')
        before = assessment(source,held,pairs)
        selected = pairs[-len(details['v71']):]
        record = dict(training_sha256=digest(path),incoming=details['warm_start'])
        for enabled,name in [(True,'paired_reward'),(False,'legacy_preference')]:
            candidate,_ = fit(stage,source,replay,fresh,pairs,paired=enabled)
            after = assessment(candidate,held,pairs)
            veto = rollback(before,after)
            if enabled:
                for k,v in learn.load(path.parent/'candidate.npz').items():
                    np.testing.assert_allclose(v,candidate[k],rtol=1.e-5,atol=1.e-7)
                compare(veto,log['rollback'],'reproduced rollback')
            record[name] = dict(metrics=after,rollback=veto,preferences=critic.preferences(candidate,pairs),
                                recent_return=pair_return(candidate,selected),fitting=critic.assessment(candidate,fresh))
            print(stage,name,{k:after[k] for k in LIMITS},veto,flush=True)
        results[stage] = record
    if publish:
        save(target,results)
    else:
        compare(results,read(target),'V71 paired optimizer ablation')
    return results


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_mutually_exclusive_group(required=True)
    sub.add_argument('--stage',choices=STAGES)
    sub.add_argument('--audit',action='store_true')
    sub.add_argument('--control',action='store_true')
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.audit:
        if args.publish:
            cli.error('The audit is read-only')
        audit()
    elif args.control:
        control(args.publish)
    else:
        train(args.stage,args.publish)
