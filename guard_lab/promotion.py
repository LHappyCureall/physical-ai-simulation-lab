"""V124. Recount physical qualification, bind reports to the frozen stack and veto regressions."""
from argparse import ArgumentParser
from pathlib import Path

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import robot
from . import criteria


def source_digest(path):
    # The native sources can be checked out with CRLF by Git on Windows.
    if path.suffix=='.cpp':
        import hashlib
        return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    return digest(path)


def assets():
    return {name:digest(getattr(robot,name)) for name in
            ('EARLY','REGRESS','MODEL','VALUE','TIP','REACH','LIFT','BASEGEN','SEED','SECOND','CONTROL','FROZEN','WORLD','POLICY','TERMINAL','HARD','VIABILITY')}


def compact(result,n):
    return {m:dict(layouts=n,successes=result[m]['successes'],breaches=result[m]['breaches'],
                   p95_ms=result[m]['all_calls']['p95_ms']) for m in ('v120','full')}


def qualify(root):
    from .score import evaluate, study
    counts = robot.independence()
    if counts['v124_gate']!=12 or counts['v124']!=120:
        raise ValueError('Overlapping panels')
    cases,files = [],{}
    for split in robot.FAMILIES:
        folder = root/'gate'/split
        cases.extend(evaluate(folder,'gate',split)['cases'])
        for file in sorted(folder.iterdir()):
            if file.suffix in ('.npz','.json','.txt'):
                files[split+'/'+file.name] = digest(file)
    scores = compact(study(cases,('v120','full')),len(cases))
    return dict(**scores,files=files,models=assets(),counts=counts)


def decide(root):
    from .score_report import report
    from .score_protocol import stability
    gate = qualify(root)
    compare(gate,read(root/'gate/results.json'),'Qualification')
    freeze = read(root/'freeze.json')
    if freeze['weights']!=assets():
        raise ValueError('Changed model since qualification')
    for path,sha in freeze['sources'].items():
        if source_digest(robot.ROOT.parents[1]/path)!=sha:
            raise ValueError('Changed online source '+path)
    for path,sha in freeze['learning'].items():
        if digest(robot.ROOT/path)!=sha:
            raise ValueError('Learning results changed '+path)
    train = read(robot.EARLY.parent/'training.json')
    if (train['hashes']['weights']!=digest(robot.EARLY)
            or train['hashes']['control']!=digest(robot.REGRESS)
            or len(train['training']['rounds'])!=3):
        raise ValueError('Wrong early-return checkpoint')
    updates = train['training']['policy']['rounds']
    if len(updates)!=3:
        raise ValueError('Incomplete policy updates')
    retained = all(r['rollback'] is False for r in train['training']['rounds']+updates)
    report(root)
    panel = read(root/'scores/paired.json')
    test = compact(panel,len(panel['cases']))
    spin = read(root/'rollout.json')['paired']['full']
    stats = stability(spin)
    upper = (stats['pooled_ci95'] or [None,None])[1]
    decision = criteria.review(gate,test,retained,spin['all']['4']['windows'],upper)
    hashes = {f:digest(root/f) for f in ('freeze.json','gate/results.json','scores/summary.json','scores/sources.json',
              'scores/paired.json','scores/ablate.json','scores/replay.json','rollout.json','early.json','checkpoints/audit.json','release.json','uncertainty.json')}
    return dict(**decision,qualification={m:gate[m] for m in test},testing=test,rotation=stats,
                models=assets(),reports=hashes,training=digest(robot.EARLY.parent/'training.json'))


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
