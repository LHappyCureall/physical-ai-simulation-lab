"""Recorded training split shared by V146 and V147. No V148 data."""
from pathlib import Path
import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare


ARCHIVE = Path(__file__).resolve().parents[1]/'reference'
TRAIN = ('focus','pivot','phase')
HOLDOUT = ('brake',)


def strokes(file):
    with np.load(file,allow_pickle=False) as f:
        z = {k:f[k] for k in ('state','phase','ticks','observed','actions','goal','servo_pose',
                              'servo_delta','servo_ticks')}
    log = read(file.with_suffix('.json'))
    for k,cmd in enumerate(z['actions']):
        if not k:
            continue
        lo,hi = map(int,z['ticks'][k:k+2])
        begin = lo+int(np.flatnonzero(z['phase'][lo:hi]==2)[0])
        plan = log['plans'][k]
        frames = []
        previous = np.zeros(2)
        for j in np.flatnonzero((z['servo_ticks']>=begin)&(z['servo_ticks']<hi)):
            t = int(z['servo_ticks'][j])-begin
            if t>=int(240.*cmd[4]):
                break
            requested = z['servo_delta'][j]
            frames.append((t,z['servo_pose'][j],previous,requested))
            previous = requested
        yield dict(cmd=cmd,plan=plan,frames=frames,start=z['observed'][k],reset=z['observed'][0],
                   goal=z['goal'],states=z['state'][:hi+1].astype(float),begin=begin)


def archive(names,files,collect):
    out = []
    for name in names:
        for family in ('low','high','west','east'):
            directory = ARCHIVE/name/'paired'/family
            for i in range(27):
                file = directory/f'full-{i:03d}.npz'
                for path in (file,file.with_suffix('.json')):
                    key = path.relative_to(ARCHIVE).as_posix()
                    if key in files:
                        raise ValueError('Overlapping folds')
                    files[key] = digest(path)
                for stroke in strokes(file):
                    out.extend(collect(**stroke))
    return out


def verify(model,coef,report,publish):
    result = model.ROOT/'fit.json'
    if publish:
        if result.exists() or model.WEIGHTS.exists():
            raise FileExistsError(model.ROOT)
        model.ROOT.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(model.WEIGHTS,coef=coef)
    np.testing.assert_allclose(model.load(),coef,atol=1.e-9,rtol=0.)
    report['weights'] = digest(model.WEIGHTS)
    if publish:
        save(result,report)
    else:
        compare(report,read(result),model.ROOT.name)
    print('Training',report['training'])
    print('Unseen recordings',report['holdout'])
