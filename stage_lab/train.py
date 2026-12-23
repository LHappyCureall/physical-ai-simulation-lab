"""V75. Learn from executed V72 commands, historical branches and two active batches."""
from argparse import ArgumentParser

import numpy as np

from budget_lab import train as returns
from clearance_lab import train as critic
from cycle_lab import train as paired
from fork_lab import train as archive
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import learn

ROOT = learn.ROOT
DEST = ROOT/'learning'
STAGES = paired.STAGES


def history(files):
    """Extend prior data with V72 full. Hold out the last five whole layouts in each scene."""
    replay,held = paired.history(files)
    for split in archive.SCENES:
        folder = ROOT.parent/'cycle/paired'/split
        for i in range(archive.N):
            rows,passed,_ = returns.read_trial(folder/f'full-{i:03d}',files)
            (replay if i<archive.CUT else held).extend(critic.label(r,passed) for r in rows)
    return replay,held


def exploration(stage,files):
    from . import robot
    return archive.exploration(stage,files,root=ROOT,robot=robot)


def prepare(stage):
    if stage not in STAGES:
        raise ValueError('Unknown learning stage')
    files = {}
    replay,held = history(files)
    pairs,details = paired.historical_pairs(files,replay)
    latest,details['v71'] = paired.branches(files,replay)
    pairs.extend(latest)
    return assemble(stage,files,replay,held,pairs,details)


def assemble(stage,files,replay,held,pairs,details,*,dest=DEST,collect=exploration):
    """Attach acquisition data after checking the incoming checkpoint and prior input hashes."""
    if stage not in STAGES:
        raise ValueError('Unknown learning stage')
    replay.extend(arm for pair in pairs for arm in pair)
    source,fresh = critic.initialize(),[]
    if stage!='seed':
        previous = STAGES[STAGES.index(stage)-1]
        path = dest/previous
        report = read(path/'training.json')
        if report['stage']!=previous or report['hashes']['weights']!=digest(path/'weights.npz'):
            raise ValueError('Changed acquisition checkpoint')
        source = learn.load(path)
        if previous!='seed':
            older,_ = collect(previous,files)
            for row in older:
                row.behavior = np.empty(0)
            replay.extend(older)
        if report['inputs']!=files:
            raise ValueError('Replay population changed since previous update')
        fresh,stats = collect(stage,files)
        details.update(previous=previous,warm_start=report['hashes']['weights'],acquisition=stats)
    return source,replay,held,fresh,pairs,details,files


def evaluate(stage,batch,candidate):
    source,replay,held,fresh,pairs,details,files = batch
    before,after = [paired.assessment(model,held,pairs) for model in (source,candidate)]
    veto = paired.rollback(before,after) if fresh else []
    kept = source if veto else candidate
    scores = dict(stage=stage,inputs=files,details=details,replay=len(replay),fresh=len(fresh),
                  gamma=returns.GAMMA,limits=paired.LIMITS,pair=paired.PAIR,anchor=archive.ANCHOR,
                  before=before,candidate=after,rollback=veto,deployed=paired.assessment(kept,held,pairs),
                  preferences=critic.preferences(kept,pairs),candidate_preferences=critic.preferences(candidate,pairs),
                  fresh_before=critic.assessment(source,fresh) if fresh else None,
                  fresh_after=critic.assessment(kept,fresh) if fresh else None)
    return scores,kept


def train(stage,publish=False,*,dest=DEST,population=prepare,label='V75'):
    if stage not in STAGES:
        raise ValueError('Unknown learning stage')
    folder = dest/stage
    if publish and folder.exists():
        raise FileExistsError(folder)
    batch = population(stage)
    source,replay,_,fresh,pairs,_,_ = batch
    candidate,trace = paired.fit(stage,source,replay,fresh,pairs)
    report,kept = evaluate(stage,batch,candidate)
    report.update(trace=trace,hashes={})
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
        compare(report,read(folder/'training.json'),label+' optimization')
    print(stage,len(replay),len(fresh),'rollback',report['rollback'],report['deployed'],
          report['preferences'],flush=True)
    return report


def audit(*,dest=DEST,population=prepare,terms=('world_cost_m','stage_cost_m')):
    """Recheck deployment versus the candidate and incoming weights without retraining."""
    for stage in STAGES:
        folder = dest/stage
        saved = read(folder/'training.json')
        batch = population(stage)
        source,replay,_,fresh,pairs,_,files = batch
        candidate = learn.load(folder/'candidate.npz')
        expected,kept = evaluate(stage,batch,candidate)
        expected.update(hashes={k:digest(folder/(k+'.npz')) for k in ('candidate','weights')})
        compare(expected,{k:saved[k] for k in expected},stage)
        for k,v in learn.load(folder).items():
            np.testing.assert_array_equal(v,kept[k])
        last = saved['trace'][-1]
        compare(critic.assessment(candidate,replay),last['replay'],'final replay errors')
        compare(paired.pair_return(candidate,pairs),last['pair_return'],'intervention return')
        if fresh:
            compare(critic.assessment(candidate,fresh),last['new'],'final acquisition errors')
            for name,model in [('candidate',candidate),('retained',kept)]:
                changes = archive.greedy_changes(stage,source,model,root=dest.parent,extra_terms=terms)
                print(stage,name,'changed greedy first commands',changes)
        print(stage,'checked',len(files),'recordings, rollback',expected['rollback'],flush=True)


def control(publish=False,*,dest=DEST,population=prepare,label='V75'):
    """Use identical trajectories and batches, changing how the new actions enter the policy loss."""
    from dataclasses import replace
    path = dest/'behavior_control.json'
    if publish and path.exists():
        raise FileExistsError(path)
    results = {}
    for stage in STAGES[1:]:
        source,replay,held,fresh,pairs,details,files = population(stage)
        log = dest/stage/'training.json'
        report = read(log)
        compare(files,report['inputs'],'same control population')
        before = paired.assessment(source,held,pairs)
        row = dict(training_sha256=digest(log),incoming=details['warm_start'])
        offline = [replace(r,behavior=np.empty(0)) for r in fresh]
        for name,rows in [('logged',fresh),('offline',offline)]:
            model,_ = paired.fit(stage,source,replay,rows,pairs)
            after = paired.assessment(model,held,pairs)
            veto = paired.rollback(before,after)
            if name=='logged':
                for k,v in learn.load(log.parent/'candidate.npz').items():
                    np.testing.assert_allclose(model[k],v,atol=1.e-7,rtol=1.e-5)
                compare(veto,report['rollback'],'reproduced update')
            row[name] = dict(metrics=after,rollback=veto,fitting=critic.assessment(model,fresh))
            print(stage,name,{k:after[k] for k in paired.LIMITS},veto,flush=True)
        results[stage] = row
    if publish:
        save(path,results)
    else:
        compare(results,read(path),label+' behavior control')
    return results


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    command = cli.add_mutually_exclusive_group(required=True)
    command.add_argument('--stage',choices=STAGES)
    command.add_argument('--audit',action='store_true')
    command.add_argument('--control',action='store_true')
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
