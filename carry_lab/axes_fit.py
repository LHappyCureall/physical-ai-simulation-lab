"""V166. Train on archived camera streams and select shrinkage on another panel."""
from argparse import ArgumentParser
import numpy as np

from belief_lab import joint
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from steady_lab import vision
from . import axes


def records(name,files,path=None):
    path = axes.ROOT.parents[1]/name if path is None else path
    manifest = path/'scores/sources.json'
    files[name+'/scores/sources.json'] = digest(manifest)
    check = read(manifest)
    logs = sorted((path/'paired').glob('*/full-*.json'))
    if len(logs)!=108:
        raise ValueError('Incomplete historical panel')
    for log in logs:
        for p in (log,log.with_suffix('.npz')):
            if digest(p)!=check[p.relative_to(path).as_posix()]:
                raise ValueError('Historical source changed')
        meta = read(log)
        with np.load(log.with_suffix('.npz'),allow_pickle=False) as f:
            trace = {k:f[k] for k in ('actions','observed','goal','ticks','state','servo_pose',
                                     'servo_ticks','servo_delta','phase')}
        yield meta,trace


def strokes(meta,z):
    index = 0
    for k,cmd in enumerate(z['actions']):
        if k==0:
            continue
        start = z['observed'][k]
        a,b = z['ticks'][k:k+2]
        first = a+int(np.flatnonzero(z['phase'][a:b]==2)[0])
        poses = []
        tracker = vision.Filter()
        previous = np.zeros(2)
        for event in meta['events'][k]:
            t = int(z['servo_ticks'][index])
            if t-first!=event['tick']:
                raise ValueError('Invalid camera timeline')
            pose = tracker.update(z['servo_pose'][index],start,cmd,t-first)
            poses.append((t-first,pose,previous,t))
            previous = z['servo_delta'][index]
            index += 1
        yield k,cmd,start,meta['plans'][k],poses
    if index!=len(z['servo_pose']):
        raise ValueError('Unassigned observation')


def samples(name,files):
    rows = []
    for meta,z in records(name,files):
        for k,cmd,start,p,frames in strokes(meta,z):
            if p['horizon']['body']!=0:
                continue
            prior = None
            frame = np.stack(joint.lateral.prior.basis(cmd))
            for tick,pose,previous,_ in frames:
                sample = joint.measure(pose,start,z['goal'],cmd,np.asarray(p['predicted'][0]),tick,
                                       previous,p['estimated_friction'],p['estimated_mass'],prior)
                if np.isfinite(pose[0]).all():
                    prior = tick,pose[0,:2].copy()
                left = int(240.*cmd[4])-tick
                if sample is not None and 7<=left<=42:
                    x,y,base = axes.inputs(sample,left)
                    actual = 1000.*frame@(z['state'][z['ticks'][k+1],0,:2]-pose[0,:2])
                    rows.append((x,y,base,actual,sample[2]))
    return rows


def fit(rows):
    x,y,base,actual,_ = map(np.stack,zip(*rows,strict=True))
    target = actual-base
    weights = np.ones(len(rows))
    for _ in range(10):
        def ridge(inputs,d):
            gram = inputs.T@(weights[:,None]*inputs)+4.*np.eye(inputs.shape[1])
            return np.linalg.solve(gram,inputs.T@(weights*target[:,d]))
        a,b = ridge(x,0),ridge(y,1)
        residual = np.column_stack((x@a,y@b))-target
        weights = np.minimum(1.,3./np.maximum(1.e-8,np.linalg.norm(residual,axis=1)))
    return dict(forward=a,left=b,response=joint.load()[-4:].reshape(2,2).copy(),blend=np.ones(2))


def score(net,rows):
    x,y,base,actual,gap = map(np.stack,zip(*rows,strict=True))
    delta = np.column_stack((x@net['forward'],y@net['left']))
    pred = base+net['blend']*np.clip(delta,-8.,8.)
    def metrics(p):
        err = np.abs(actual-p)
        distance = np.linalg.norm(err,axis=1)
        return dict(mean_mm=float(distance.mean()),p95_mm=float(np.percentile(distance,95)),
                    axes_mm=err.mean(0).tolist(),
                    short_hits=int(((gap[:,0]-actual[:,0]>10.)&(gap[:,0]-p[:,0]>10.)).sum()))
    return dict(observations=len(rows),short=int((gap[:,0]-actual[:,0]>10.).sum()),
                base=metrics(base),updated=metrics(pred))


def train(publish=False):
    files = {}
    training = samples('belief',files)+samples('steady',files)
    net = fit(training)
    tune = samples('choice',files)
    opt = np.arange(0.,1.01,.125)
    grid = [score(dict(net,blend=np.full(2,v)),tune)['updated']['axes_mm'] for v in opt]
    net['blend'] = opt[np.argmin(grid,axis=0)]
    holdout = samples('evidence',files)
    report = dict(sources=files,parent=digest(joint.WEIGHTS),blend=net['blend'].tolist(),
                  train=score(net,training),calibration=score(net,tune),historical=score(net,holdout))
    path = axes.ROOT/'fit.json'
    if publish:
        if path.exists() or axes.WEIGHTS.exists():
            raise FileExistsError(path)
        axes.ROOT.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(axes.WEIGHTS,**net)
    for k,v in axes.load().items():
        np.testing.assert_allclose(v,net[k],atol=1.e-10,rtol=0.)
    report['weights'] = digest(axes.WEIGHTS)
    if publish:
        save(path,report)
    else:
        compare(report,read(path),'joint residual training')
    print('V166',report['blend'],report['historical'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    train(**vars(cli.parse_args()))
