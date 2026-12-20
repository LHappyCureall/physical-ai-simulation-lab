"""V67 execution-return learning with physical branch pairs and replay distillation."""
from argparse import ArgumentParser

import numpy as np

from budget_lab import train as base
from clearance_lab import train as old
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import learn

ROOT = learn.ROOT
DEST = ROOT/'learning'
STAGES = old.STAGES
SCENES = ('low','high','west','east')
N, CUT = 27, 22
# A replayed state's teacher is the network used for acquisition at stage start.
ANCHOR = dict(policy=.6, value=.2, reach=.2)


def history(files):
    """Add V64's four historical scene families. Hold out the last five layouts in each."""
    replay, held = old.history(files)
    for s in SCENES:
        for case in range(N):
            stem = ROOT.parent/'clearance/paired'/s/f'full-{case:03d}'
            rows,ok,_ = base.read_trial(stem,files)
            (replay if case<CUT else held).extend(old.label(r,ok) for r in rows)
    return replay, held


def past_pairs(files, replay):
    first, v57 = old.legacy_pairs(files,replay)
    second, v63 = old.branches(files,replay)
    return first+second,dict(v57=v57,v63=v63)


def anchored(net, teacher, replay):
    """Equal weight per decision. Keep the policy, return and reach outputs near the frozen teacher."""
    x,start,group,_,_ = base.pack(replay)
    h,out = learn.forward(net,x)
    ref = learn.forward(teacher,x)[1]
    p = base.distribution(out[:,1],start,group)
    q = base.distribution(ref[:,1],start,group)
    sizes = np.bincount(group)[group]
    dy = np.empty_like(out)
    dy[:,1] = ANCHOR['policy']*(p-q)
    dy[:,0] = ANCHOR['value']*(out[:,0]-ref[:,0])/sizes
    dy[:,2] = ANCHOR['reach']*(learn.sigmoid(out[:,2])-learn.sigmoid(ref[:,2]))/sizes
    dy /= len(start)
    dh = (dy@net['v'].T)*(1.-h*h)
    return dict(w=x.T@dh,b=dh.sum(0),v=h.T@dy,c=dy.sum(0))


def fit(stage, source, replay, fresh, pairs, *, distill=True):
    rng = np.random.default_rng(670071+STAGES.index(stage))
    net = {k:v.copy() for k,v in source.items()}
    mean,square = ({k:np.zeros_like(v) for k,v in net.items()} for _ in range(2))
    steps,lr = (480,.0024) if stage=='seed' else (96,.00025)
    def sample(data,count):
        return [data[i] for i in rng.integers(len(data),size=count)]
    trace = []
    for t in range(1,steps+1):
        past = sample(replay,48 if fresh else 64)
        batch = past+sample(fresh,16) if fresh else past
        gradients = old.gradient(net,source,batch,sample(pairs,12))
        if fresh and distill:
            for k,d in anchored(net,source,past).items():
                gradients[k] += d
        for k,g in gradients.items():
            mean[k] = .9*mean[k]+.1*g
            square[k] = .999*square[k]+.001*g**2
            net[k] -= lr*(mean[k]/(1.-.9**t))/(np.sqrt(square[k]/(1.-.999**t))+1.e-8)
        if t%(steps//4)==0:
            trace.append(dict(step=t,replay=old.assessment(net,replay),
                              new=old.assessment(net,fresh) if fresh else None))
    return net,trace


def complete(folder):
    if (folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists():
        raise ValueError(f'Incomplete acquisition in {folder}')
    return read(folder/'manifest.json')


def branches(files, replay, *, root=ROOT, branch=None):
    """Pair two physical suffixes per failed development state. Default to the V65 study."""
    if branch is None:
        from . import branch
    parents = {r.key:r for r in replay if r.stroke==3 and not r.success}
    pairs,details = [],[]
    for split in SCENES:
        folder = root/'branches'/split
        schedule, manifest = branch.schedule(split),complete(folder)
        names = [f"{m}-{d['case']:03d}" for d in schedule['cases'] for m in d['order']]
        if (read(folder/'schedule.json')!=schedule or manifest['recordings']!=names
                or any(manifest[k]!=v for k,v in schedule.items())):
            raise ValueError('Unexpected intervention schedule')
        for item in schedule['cases']:
            i = item['case']
            if not 0<=i<CUT or item['fork_index']!=3:
                raise ValueError('Expected a development layout and fourth push')
            stem = branch.source(split,i)
            parent = parents[stem.relative_to(root.parent).as_posix()]
            pool = read(stem.with_suffix('.json'))['plans'][3]['horizon']['finalists']
            feasible = [j for j,p in enumerate(pool) if p['feasible']]
            pair,summary = [],dict(case=i,split=split,stroke=3)
            for mode,key in [('factual','selected'),('alternative','alternative')]:
                path = folder/f'{mode}-{i:03d}'
                data = read(path.with_suffix('.json'))
                h = data['plans'][3]['horizon']
                if ((data['split'],data['case'],data['mode'],data['fork_index'])!=(split,i,mode,3)
                        or h['finalists']!=pool or h['selected']!=item[key]):
                    raise ValueError('Wrong intervention or changed parent pool')
                (row,),ok,breach = base.read_trial(path,files,fork=True)
                if feasible[row.selected]!=item[key]:
                    raise ValueError('Executed push does not match the schedule')
                row.x = parent.x
                pair.append(old.label(row,ok))
                summary[mode] = dict(index=item[key],target=row.target,success=ok,breach=breach)
            pairs.append(tuple(pair))
            details.append(summary)
    return pairs,details


def exploration(stage, files, *, root=ROOT, robot=None):
    if robot is None:
        from . import robot
    if stage not in STAGES[1:]:
        raise ValueError('Only the two acquisition rounds can supply policy updates')
    modes,spec,generate = robot.protocol(stage)
    if tuple(modes)!=('explore',) or tuple(spec)!=('low','high') or any(s[1]!=8 for s in spec.values()):
        raise ValueError('Expected two sets of eight layouts')
    checkpoint = root/'learning'/STAGES[STAGES.index(stage)-1]/'weights.npz'
    teacher = learn.load(checkpoint)
    rows = []
    stats = dict(trials=0,successes=0,breaches=0,changed_commands=0)
    roster = [f'explore-{i:03d}' for i in range(8)]
    for split in spec:
        folder = root/stage/split
        meta = complete(folder)
        if (meta['recordings']!=roster or meta['model_sha256']!=digest(checkpoint)
                or (meta['block'],meta['split'],meta['seed'])!=(stage,split,spec[split][0])):
            raise ValueError('Exploration roster, layout or policy mismatch')
        for i,(name,(initial,goal,_)) in enumerate(zip(roster,generate(split),strict=True)):
            path = folder/name
            with np.load(path.with_suffix('.npz'),allow_pickle=False) as z:
                np.testing.assert_allclose(z['initial'],initial,rtol=0.,atol=1.e-7)
                np.testing.assert_allclose(z['goal'],goal,rtol=0.,atol=1.e-7)
            log = read(path.with_suffix('.json'))
            if (log['case'],log['split'],log['mode'])!=(i,split,'explore'):
                raise ValueError('Wrong exploration record')
            trial,ok,breach = base.read_trial(path,files)
            stats['trials'] += 1
            stats['successes'] += int(ok)
            stats['breaches'] += int(breach)
            for row in trial:
                h = log['plans'][row.stroke]['horizon']
                pool,pick = h['finalists'],h['selected']
                valid = [j for j,r in enumerate(pool) if r['feasible']]
                p = np.asarray(h['learning']['behavior_p'],float)
                row.behavior = base.behavior(pool,pick,valid,p)
                expected = [[pool[j][a] for a in ('value','logit','reach')] for j in valid]
                np.testing.assert_allclose(learn.predict(teacher,row.x),expected,atol=1.e-6,rtol=1.e-5)
                best = min(valid,key=lambda j:pool[j]['cost_m'])
                stats['changed_commands'] += int(pool[pick]['commands'][0]!=pool[best]['commands'][0])
                rows.append(old.label(row,ok))
    if not rows:
        raise ValueError('Expected executed post-probe decisions')
    stats.update(decisions=len(rows),mixed=sum(np.count_nonzero(r.behavior)>1 for r in rows),
                 selected_probability=[float(r.behavior[r.selected]) for r in rows])
    return rows,stats


def continuation(stage, files, replay, pairs, details):
    previous = STAGES[STAGES.index(stage)-1]
    parent = DEST/previous
    report = read(parent/'training.json')
    incoming = digest(parent/'weights.npz')
    if report['stage']!=previous or report['hashes']['weights']!=incoming:
        raise ValueError('Changed warm start')
    extra,details['v65'] = branches(files,replay)
    pairs.extend(extra)
    if previous!='seed':
        earlier,_ = exploration(previous,files)
        for row in earlier:
            row.behavior = np.empty(0)
        replay.extend(earlier)
    if any(files.get(k)!=v for k,v in report['inputs'].items()):
        raise ValueError('Earlier execution data changed')
    fresh,stats = exploration(stage,files)
    details.update(previous=previous,warm_start=incoming,acquisition=stats)
    return learn.load(parent),fresh


def train(stage, publish=False):
    if stage not in STAGES:
        raise ValueError('Unexpected learning stage')
    folder = DEST/stage
    if publish and folder.exists():
        raise FileExistsError(folder)
    files = {}
    replay,held = history(files)
    pairs,details = past_pairs(files,replay)
    source,fresh = old.initialize(),[]
    if stage!='seed':
        source,fresh = continuation(stage,files,replay,pairs,details)
    replay.extend(r for pair in pairs for r in pair)
    candidate,trace = fit(stage,source,replay,fresh,pairs)
    before,after = [old.assessment(net,held) for net in (source,candidate)]
    issues = old.rollback(before,after) if stage!='seed' else []
    retained = source if issues else candidate
    report = dict(stage=stage,inputs=files,gamma=base.GAMMA,limits=old.LIMITS,anchor=ANCHOR,
                  replay=len(replay),fresh=len(fresh),details=details,trace=trace,
                  before=before,candidate=after,rollback=issues,deployed=old.assessment(retained,held),
                  preferences=old.preferences(retained,pairs),candidate_preferences=old.preferences(candidate,pairs),
                  fresh_before=old.assessment(source,fresh) if fresh else None,
                  fresh_after=old.assessment(retained,fresh) if fresh else None,hashes={})
    if publish:
        folder.mkdir(parents=True)
    for name,net in [('candidate',candidate),('weights',retained)]:
        path = folder/(name+'.npz')
        if publish:
            np.savez_compressed(path,**net)
        for k,v in learn.load(path).items():
            np.testing.assert_allclose(v,net[k],atol=1.e-7,rtol=1.e-5)
        report['hashes'][name] = digest(path)
    if publish:
        save(folder/'training.json',report)
    else:
        compare(report,read(folder/'training.json'),'V67 training')
    print(stage, 'replay',len(replay),'fresh',len(fresh),'rollback',issues,
          report['deployed'],report['preferences'],flush=True)
    return report


def greedy_changes(stage, incoming, updated, *, root=ROOT, extra_terms=()):
    """Hold each acquisition state and feasible pool fixed while replacing the three heads."""
    from copy import deepcopy
    from . import planner
    changed = total = 0
    for path in sorted((root/stage).glob('*/explore-*.json')):
        log = read(path)
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as z:
            obs,goal,actions = z['observed'],z['goal'],z['actions']
        for k in range(1,len(actions)):
            pool = log['plans'][k]['horizon']['finalists']
            def greedy(net):
                new = deepcopy(pool)
                for row in new:
                    row['onset_cost_m'] /= .45
                    row['cost_m'] = row['base_cost_m']+row['onset_cost_m']+row['pose_cost_m']/.70
                scores = learn.infer(net,obs[k],obs[0],goal,5-k,new)
                planner.adjust(new,scores,obs[k],goal,5-k,'explore')
                for row in new:
                    row['cost_m'] += row['fork_cost_m']+sum(row[k] for k in extra_terms)
                if net is incoming:
                    np.testing.assert_allclose([r['cost_m'] for r in new],
                                               [r['cost_m'] for r in pool],atol=1.e-8)
                best = min((r for r in new if r['feasible']),key=lambda r:r['cost_m'])
                return best['commands'][0]
            changed += int(greedy(incoming)!=greedy(updated))
            total += 1
    return changed,total


def audit():
    """Check archived inputs, reported scores and model selection without fitting again."""
    files = {}
    replay,held = history(files)
    pairs,details = past_pairs(files,replay)
    deployed = old.initialize()
    fresh = []
    for stage in STAGES:
        folder = DEST/stage
        report = read(folder/'training.json')
        if stage=='round1':
            extra,details['v65'] = branches(files,replay)
            pairs.extend(extra)
        if stage!='seed':
            replay.extend(fresh)
            warm = DEST/STAGES[STAGES.index(stage)-1]
            fresh,info = exploration(stage,files)
            details.update(previous=warm.name,warm_start=digest(warm/'weights.npz'),acquisition=info)
            compare(old.assessment(deployed,fresh),report['fresh_before'],'incoming acquisition')
        compare(details,report['details'],'training population')
        compare(files,report['inputs'],'source identities')
        compare(old.LIMITS,report['limits'],'retention limits')
        compare(ANCHOR,report['anchor'],'distillation')
        compare({k:digest(folder/(k+'.npz')) for k in ('candidate','weights')},report['hashes'],'weights')
        if (report['stage']!=stage or report['gamma']!=base.GAMMA
                or report['replay']!=len(replay)+2*len(pairs) or report['fresh']!=len(fresh)):
            raise ValueError('Training protocol mismatch')
        before = old.assessment(deployed,held)
        compare(before,report['before'],'incoming retention')
        candidate = learn.load(folder/'candidate.npz')
        after = old.assessment(candidate,held)
        compare(after,report['candidate'],'candidate retention')
        veto = old.rollback(before,after) if stage!='seed' else []
        compare(veto,report['rollback'],'retention decision')
        expected = deployed if veto else candidate
        incoming = deployed
        deployed = learn.load(folder)
        for key,param in expected.items():
            np.testing.assert_array_equal(param,deployed[key])
        compare(old.assessment(deployed,held),report['deployed'],'deployed retention')
        if fresh:
            compare(old.assessment(candidate,fresh),report['trace'][-1]['new'],'candidate acquisition')
            compare(old.assessment(deployed,fresh),report['fresh_after'],'deployed acquisition')
            print(stage,'first-command changes / total',greedy_changes(stage,incoming,deployed))
            print(stage,'V65 rankings',old.preferences(deployed,extra))
            if stage=='round1':
                print('seed V65 rankings',old.preferences(incoming,extra))
        compare(old.preferences(deployed,pairs),report['preferences'],'deployed rankings')
        compare(old.preferences(candidate,pairs),report['candidate_preferences'],'candidate rankings')
        print(stage,'verified',len(files),'recordings, rollback',veto,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_mutually_exclusive_group(required=True)
    commands.add_argument('--stage',choices=STAGES)
    commands.add_argument('--audit',action='store_true')
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.audit:
        if args.publish:
            cli.error('The audit is read-only')
        audit()
    else:
        train(args.stage,args.publish)
