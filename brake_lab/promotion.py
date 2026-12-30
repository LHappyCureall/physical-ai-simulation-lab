"""Use V46 unless independent evidence and frozen training checks all pass."""
from argparse import ArgumentParser
from pathlib import Path

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from guard_lab.promotion import source_digest
from . import robot,criteria


def assets():
    return {name:digest(getattr(robot,name)) for name in
            ('SPIN','SPIN139','SPIN135','BRAKE','UTILITY','CONTACT','RISK','SAFE','POLICY134','LATERAL','TAIL','ACTOR','SWEEP','LEARN','EARLY','REGRESS','MODEL','VALUE','TIP','REACH','LIFT',
             'BASEGEN','SEED','SECOND','CONTROL','FROZEN','WORLD','POLICY','TERMINAL',
             'HARD','VIABILITY','PRIOR','EVENT','UNIFORM')} | {'transfer':digest(robot.v120.WORLD)}


def compact(result,n):
    if result['layouts']!=n:
        raise ValueError('Incomplete physical panel')
    return {m:dict(layouts=n,successes=result[m]['successes'],breaches=result[m]['breaches'],
                   p95_ms=result[m]['all_calls']['p95_ms']) for m in ('v140','full')}


def qualify(root):
    from .score import evaluate_both
    counts = robot.independence()
    if counts['v144_gate']!=12 or counts['v144']!=120:
        raise ValueError('Overlapping panels')
    files = {}
    for split in robot.FAMILIES:
        folder = root/'gate'/split
        for file in sorted(folder.iterdir()):
            if file.suffix in ('.npz','.json','.txt'):
                files[split+'/'+file.name] = digest(file)
    scores = compact(evaluate_both(root,'gate'),12)
    return dict(**scores,files=files,models=assets(),counts=counts)


def decide(root):
    from .score_report import report
    from .score_protocol import stability
    from .freeze import freeze
    freeze()
    gate = qualify(root)
    compare(gate,read(root/'gate/results.json'),'Qualification')
    train = read(robot.POLICY134.parent/'training.json')
    if train['hashes']['weights']!=digest(robot.POLICY134):
        raise ValueError('Wrong third-push checkpoint')
    learner = read(robot.SAFE.parent/'fit.json')
    if learner['weights']!=digest(robot.SAFE):
        raise ValueError('Wrong constrained critic')
    tail = read(robot.UTILITY.parent/'fit.json')
    if tail['weights']!=digest(robot.UTILITY):
        raise ValueError('Wrong risk-sensitive checkpoint')
    retained = tail['retained'] is True and train['retained'] is True and learner['retained'] is True
    report(root)
    test = compact(read(root/'scores/paired.json'),108)
    spin = read(root/'rollout.json')['paired']['full']
    stats = stability(spin)
    upper = (stats['pooled_ci95'] or [None,None])[1]
    decision = criteria.review(gate,test,retained,spin['all']['4']['windows'],upper)
    hashes = {f:digest(root/f) for f in ('freeze.json','gate/results.json','scores/summary.json',
              'scores/sources.json','scores/paired.json','scores/ablate.json','scores/replay.json',
              'rollout.json','policy/fit.json','branches/audit.json','stop/fit.json','uncertainty.json')}
    return dict(**decision,qualification={m:gate[m] for m in test},testing=test,rotation=stats,
                models=assets(),reports=hashes,training=digest(robot.SAFE.parent/'fit.json'))


def active(root=robot.ROOT):
    try:
        recorded = read(root/'promotion.json')
        actual = decide(root)
        compare(actual,recorded,'Promotion record')
        return actual['default']
    except (OSError,KeyError,ValueError,TypeError,IndexError,AssertionError):
        return 'v46'


def run(root,gate=False,publish=False):
    path = root/('gate/results.json' if gate else 'promotion.json')
    if publish and path.exists():
        raise FileExistsError(path)
    result = qualify(root) if gate else decide(root)
    if publish:
        save(path,result)
    else:
        compare(result,read(path),'Policy review')
    print({k:v for k,v in result.items() if k not in ('counts','models','reports','files')})


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=robot.ROOT)
    cli.add_argument('--gate',action='store_true')
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
