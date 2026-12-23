"""V79. Fit paired physical returns on V76 failures and fresh policy executions."""
from argparse import ArgumentParser

from stage_lab import train as prior
from . import branch,learn

ROOT = learn.ROOT
DEST = ROOT/'learning'
STAGES = prior.STAGES
TERMS = ('world_cost_m','stage_cost_m','drive_cost_m','guard_cost_m')


def exploration(stage,files):
    from . import robot
    return prior.archive.exploration(stage,files,root=ROOT,robot=robot)


def history(files):
    """Add only the V76 full controller. Reserve the final five cases in each family."""
    replay,held = prior.history(files)
    for split in prior.archive.SCENES:
        for i in range(prior.archive.N):
            records,ok,_ = prior.returns.read_trial(branch.source(split,i),files)
            (replay if i<prior.archive.CUT else held).extend(prior.critic.label(r,ok) for r in records)
    return replay,held


def prepare(stage):
    files = {}
    replay,held = history(files)
    pairs,details = prior.paired.historical_pairs(files,replay)
    v71,details['v71'] = prior.paired.branches(files,replay)
    v79,details['v79'] = prior.archive.branches(files,replay,root=ROOT,branch=branch)
    return prior.assemble(stage,files,replay,held,pairs+v71+v79,details,dest=DEST,collect=exploration)


def train(stage,publish=False):
    return prior.train(stage,publish,dest=DEST,population=prepare,label='V79')


def recent_scores():
    """Report new V79 intervention rankings separately from the 76-pair selection criterion."""
    parents = []
    for split,items in branch.DESIGN.items():
        for i,k in items:
            rows,ok,_ = prior.returns.read_trial(branch.source(split,i),{})
            parents.append(prior.critic.label(rows[k-2],ok))
    pairs,_ = prior.archive.branches({},parents,root=ROOT,branch=branch)
    scores = {}
    for stage in STAGES:
        net = learn.load(DEST/stage)
        scores[stage] = dict(expected_return=prior.paired.pair_return(net,pairs),
                             **prior.critic.preferences(net,pairs))
    return scores


def audit():
    prior.audit(dest=DEST,population=prepare,terms=TERMS)
    print('V79 subset',recent_scores())


def control(publish=False):
    return prior.control(publish,dest=DEST,population=prepare,label='V79')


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
