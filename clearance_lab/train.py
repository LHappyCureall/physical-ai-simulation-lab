"""V63 learning from executed returns, matched failure branches and continued exploration."""
from argparse import ArgumentParser
from dataclasses import dataclass

import numpy as np

from budget_lab import train as prior
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import learn

ROOT = learn.ROOT
DEST = ROOT/'learning'
STAGES = ('seed', 'round1', 'round2')
LIMITS = dict(rmse=.008, policy_nll=.020, brier=.005, late_brier=.010)
# Number of historical layouts per scene and first held-out index.
ARCHIVE = dict(passage=(52, 44), continual=(54, 46), terminal=(54, 46), budget=(27, 22))


@dataclass
class Decision(prior.Decision):
    success: bool


def label(row, success):
    return Decision(**vars(row), success=bool(success))


def history(files):
    replay, held = [], []
    for name, (count, cut) in ARCHIVE.items():
        groups = ('low', 'high', 'west', 'east') if name == 'budget' else ('low', 'high')
        for split in groups:
            folder = ROOT.parent/name/'paired'/split
            for i in range(count):
                rows, ok, _ = prior.read_trial(folder/f'full-{i:03d}', files)
                (replay if i < cut else held).extend(label(r, ok) for r in rows)
    return replay, held


def legacy_pairs(files, replay):
    from budget_lab.branch import DESIGN
    keys = [[s, i] for s in DESIGN for i, _ in DESIGN[s] if i < ARCHIVE['terminal'][1]]
    rows, details = prior.paired_data(keys, files, replay)
    pairs = [(label(a,d['factual']['success']), label(b,d['alternative']['success']))
             for (a,b),d in zip(rows,details,strict=True)]
    return pairs, details


def initialize():
    rng = np.random.default_rng(630051)
    return {k: rng.normal(0., .12 if k=='w' else .035, shape)
            if len(shape)==2 else np.zeros(shape) for k,shape in learn.SHAPES.items()}


def assessment(net, rows):
    base = prior.assessment(net, rows)
    chosen = np.stack([r.x[r.selected] for r in rows])
    p = learn.predict(net, chosen)[:, 2]
    y = np.array([float(r.success) for r in rows])
    late = np.array([r.stroke >= 3 for r in rows])
    err = (p-y)**2
    bce = -np.log(np.where(y>0, p, 1.-p).clip(1.e-12))
    return dict(**base, joint_rate=float(y.mean()), predicted_rate=float(p.mean()),
                brier=float(err.mean()), reach_nll=float(bce.mean()),
                late_rows=int(late.sum()), late_brier=float(err[late].mean()) if late.any() else None)


def preferences(net, pairs):
    z = learn.predict(net, np.stack([r.x[r.selected] for pair in pairs for r in pair]))
    gain = np.array([a.target-b.target for a,b in pairs])
    diff = z[::2]-z[1::2]
    labels = np.array([int(a.success)-int(b.success) for a,b in pairs])
    return dict(pairs=len(pairs), distinct_returns=int((gain!=0.).sum()),
                value_wins=int((gain*diff[:,0]>0.).sum()), policy_wins=int((gain*diff[:,1]>0.).sum()),
                discordant_passes=int((labels!=0).sum()), reach_wins=int((labels*diff[:,2]>0.).sum()))


def gradient(net, reference, rows, pairs):
    # Reuse the V59 Huber critic, policy gradient and matched preference loss.
    # Its third logit has zero data gradient. Add Bernoulli loss on the executed action.
    g = prior.gradient(net, reference, rows, pairs)
    x = np.stack([r.x[r.selected] for r in rows])
    hidden, logits = learn.forward(net,x)
    error = learn.sigmoid(logits[:,2])-np.array([float(r.success) for r in rows])
    slope = .5*error/len(rows)
    g['v'][:,2] += hidden.T@slope
    g['c'][2] += slope.sum()
    dh = (slope[:,None]*net['v'][:,2])*(1.-hidden**2)
    g['w'] += x.T@dh
    g['b'] += dh.sum(0)
    return g


def fit(source, replay, fresh, pairs, stage):
    rng = np.random.default_rng(630071+STAGES.index(stage))
    net = {k:v.copy() for k,v in source.items()}
    moments = [{k:np.zeros_like(a) for k,a in net.items()} for _ in range(2)]
    steps, lr = (400,.0025) if stage=='seed' else (96,.00045)
    trace = []
    def sample(data, count):
        return [data[j] for j in rng.integers(len(data), size=count)]
    for t in range(1, steps+1):
        batch = sample(replay,48)+sample(fresh,16) if fresh else sample(replay,64)
        g = gradient(net, source, batch, sample(pairs,12))
        for k,grad in g.items():
            m,v = moments
            m[k] = .9*m[k]+.1*grad
            v[k] = .999*v[k]+.001*grad**2
            net[k] -= lr*(m[k]/(1.-.9**t))/(np.sqrt(v[k]/(1.-.999**t))+1.e-8)
        if t%(steps//4)==0:
            trace.append(dict(step=t, replay=assessment(net,replay),
                              fresh=assessment(net,fresh) if fresh else None))
    return net, trace


def rollback(before, after):
    if not all(np.isfinite(row[k]) for row in (before, after) for k in LIMITS):
        raise ValueError('Invalid retention metric')
    return [k for k,slack in LIMITS.items() if after[k]>before[k]+slack]


def branches(files, replay):
    """V63 action pairs use the same archived frame and the newly executed suffix returns."""
    from . import branch
    pairs, outcomes = [], []
    for split in branch.DESIGN:
        folder = ROOT/'branches'/split
        schedule = branch.schedule(split)
        manifest = read(folder/'manifest.json')
        recordings = [f"{m}-{d['case']:03d}" for d in schedule['cases'] for m in d['order']]
        if (schedule != read(folder/'schedule.json') or manifest['recordings']!=recordings
                or any(manifest[k]!=schedule[k] for k in schedule)):
            raise ValueError('Invalid physical restart schedule')
        for entry in schedule['cases']:
            i,k = entry['case'],entry['fork_index']
            if not 0<=i<ARCHIVE['budget'][1]:
                raise ValueError('V63 restart is outside the fitting split')
            stem = branch.source(split,i)
            source = stem.relative_to(ROOT.parent).as_posix()
            parent, = [r for r in replay if r.key==source and r.stroke==k]
            if parent.success:
                raise ValueError('Expected a failed parent')
            pool = read(stem.with_suffix('.json'))['plans'][k]['horizon']['finalists']
            valid = [j for j,p in enumerate(pool) if p['feasible']]
            pair,info = [],dict(split=split,case=i,stroke=k)
            for mode in branch.MODES:
                path = folder/f'{mode}-{i:03d}'
                log = read(path.with_suffix('.json'))
                pick = entry['selected' if mode=='factual' else 'alternative']
                h = log['plans'][k]['horizon']
                if ((log['split'],log['case'],log['fork_index'],log['mode'])!=(split,i,k,mode)
                        or h['finalists']!=pool or h['selected']!=pick):
                    raise ValueError('Invalid V63 paired intervention')
                trial,ok,breach = prior.read_trial(path,files,fork=True)
                row, = trial
                if row.selected!=valid.index(pick):
                    raise ValueError('Unexpected restored command')
                row.x = parent.x
                pair.append(label(row,ok))
                info[mode] = dict(index=pick,target=row.target,success=ok,breach=breach)
            pairs.append(tuple(pair))
            outcomes.append(info)
    return pairs, outcomes


def exploration(stage, files):
    if stage not in STAGES[1:]:
        raise ValueError('Only the two acquisition rounds may enter online learning')
    from . import robot
    modes, specs, schedule = robot.protocol(stage)
    if tuple(modes)!=('explore',) or tuple(specs)!=('low','high'):
        raise ValueError('Unexpected exploration roster')
    path = DEST/STAGES[STAGES.index(stage)-1]/'weights.npz'
    online = learn.load(path)
    rows, successes, breaches, changes, trials = [],0,0,0,0
    for split in specs:
        folder = ROOT/stage/split
        m = read(folder/'manifest.json')
        roster = [f'explore-{i:03d}' for i in range(specs[split][1])]
        if (m['recordings']!=roster or m['seed']!=specs[split][0] or m['model_sha256']!=digest(path)
                or m['block']!=stage or m['split']!=split):
            raise ValueError('Acquisition used the wrong model or layout')
        for i,(stem,(initial,goal,_)) in enumerate(zip(roster,schedule(split),strict=True)):
            file = folder/stem
            log = read(file.with_suffix('.json'))
            if (log['mode'],log['split'],log['case'])!=('explore',split,i):
                raise ValueError('Unexpected execution identity')
            with np.load(file.with_suffix('.npz'),allow_pickle=False) as z:
                np.testing.assert_allclose(z['initial'],initial,atol=1.e-7,rtol=0.)
                np.testing.assert_allclose(z['goal'],goal,atol=1.e-7,rtol=0.)
            trial,ok,breach = prior.read_trial(file,files)
            trials += 1
            successes += int(ok)
            breaches += int(breach)
            for row in trial:
                h = log['plans'][row.stroke]['horizon']
                pool = h['finalists']
                valid = [j for j,r in enumerate(pool) if r['feasible']]
                raw = np.array(h['learning']['behavior_p'],float)
                row.behavior = prior.behavior(pool,h['selected'],valid,raw)
                expected = [[pool[j][a] for a in ('value','logit','reach')] for j in valid]
                np.testing.assert_allclose(learn.predict(online,row.x),expected,atol=1.e-6,rtol=1.e-5)
                best = min(valid,key=lambda j:pool[j]['cost_m'])
                changes += int(pool[h['selected']]['commands'][0]!=pool[best]['commands'][0])
                rows.append(label(row,ok))
    if not rows:
        raise ValueError('No executed post-probe decisions')
    return rows,dict(trials=trials,successes=successes,breaches=breaches,decisions=len(rows),
                     mixed=sum(np.count_nonzero(r.behavior)>1 for r in rows),changed_commands=changes,
                     selected_probability=[float(r.behavior[r.selected]) for r in rows])


def continuation(stage, files, replay, pairs, details):
    previous = STAGES[STAGES.index(stage)-1]
    parent = DEST/previous
    log = read(parent/'training.json')
    if log['stage']!=previous or log['hashes']['weights']!=digest(parent/'weights.npz'):
        raise ValueError('Changed warm start')
    if previous!='seed':
        earlier,_ = exploration(previous,files)
        for row in earlier:
            row.behavior = np.empty(0)
        replay.extend(earlier)
    fresh,stats = exploration(stage,files)
    extra,details['v63'] = branches(files,replay)
    pairs.extend(extra)
    if any(files.get(key)!=value for key,value in log['inputs'].items()):
        raise ValueError('Earlier execution data changed')
    details.update(previous=previous,warm_start=log['hashes']['weights'],acquisition=stats)
    return learn.load(parent),fresh


def train(stage, publish=False):
    if stage not in STAGES:
        raise ValueError('Only learning stages can be trained')
    folder = DEST/stage
    if publish and folder.exists():
        raise FileExistsError(folder)
    files = {}
    replay, held = history(files)
    pairs, historical = legacy_pairs(files, replay)
    details = dict(v57=historical)
    previous, fresh = initialize(), []
    if stage!='seed':
        previous, fresh = continuation(stage, files, replay, pairs, details)
    # Replay the two interventions once each. Do not duplicate the trajectory prefix.
    replay.extend(row for pair in pairs for row in pair)
    candidate, trace = fit(previous, replay, fresh, pairs, stage)
    before, after = [assessment(net, held) for net in (previous, candidate)]
    issues = rollback(before, after) if stage!='seed' else []
    deployed = previous if issues else candidate
    report = dict(stage=stage, inputs=files, gamma=prior.GAMMA, limits=LIMITS,
                  replay=len(replay), fresh=len(fresh), details=details, trace=trace,
                  before=before, candidate=after, rollback=issues,
                  deployed=assessment(deployed,held), preferences=preferences(deployed,pairs),
                  fresh_before=assessment(previous,fresh) if fresh else None,
                  fresh_after=assessment(deployed,fresh) if fresh else None, hashes={})
    if publish:
        folder.mkdir(parents=True)
    for name, net in [('candidate',candidate), ('weights',deployed)]:
        path = folder/(name+'.npz')
        if publish:
            np.savez_compressed(path, **net)
        for k,v in learn.load(path).items():
            np.testing.assert_allclose(v,net[k],atol=1.e-7,rtol=1.e-5)
        report['hashes'][name] = digest(path)
    if publish:
        save(folder/'training.json',report)
    else:
        compare(report,read(folder/'training.json'),'V63 fitting')
    print(stage, 'replay',len(replay),'fresh',len(fresh),'rollback', issues, report['deployed'],
          report['preferences'], flush=True)
    return report


def audit():
    """Review the published checkpoints and source identities without optimizing again."""
    files = {}
    replay,held = history(files)
    earlier,_ = legacy_pairs(files,replay)
    extra_files = {}
    current,_ = branches(extra_files,replay)
    for stage in STAGES:
        folder = DEST/stage
        report = read(folder/'training.json')
        if stage!='seed':
            files.update(extra_files)
            fresh,stats = exploration(stage,files)
            compare(stats,report['details']['acquisition'],'exploration')
            compare(assessment(net,fresh),report['fresh_before'],'incoming acquisition')
            compare(assessment(net,held),report['before'],'incoming retention')
            if digest(previous/'weights.npz')!=report['details']['warm_start']:
                raise ValueError('Warm-start identity mismatch')
        compare(files,report['inputs'],'source identity')
        compare(LIMITS,report['limits'],'retention limits')
        compare({k:digest(folder/(k+'.npz')) for k in ('candidate','weights')},
                report['hashes'],'parameter identity')
        candidate = learn.load(folder/'candidate.npz')
        after = assessment(candidate,held)
        compare(after,report['candidate'],'retention')
        veto = rollback(report['before'],after) if stage!='seed' else []
        compare(veto,report['rollback'],'retention decision')
        expected = net if veto else candidate
        net = learn.load(folder)
        for name,param in net.items():
            np.testing.assert_array_equal(param,expected[name])
        compare(assessment(net,held),report['deployed'],'retained errors')
        if stage!='seed':
            compare(assessment(net,fresh),report['fresh_after'],'retained fresh errors')
        compare(preferences(net,earlier if stage=='seed' else earlier+current),
                report['preferences'],'preference counts')
        print(stage,'rollback',veto,'V63 pair diagnostics',
              dict(candidate=preferences(candidate,current),retained=preferences(net,current)))
        previous = folder


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--stage',choices=STAGES)
    mode.add_argument('--audit',action='store_true')
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.audit:
        if args.publish:
            cli.error('The audit is read-only')
        audit()
    else:
        train(args.stage,args.publish)
