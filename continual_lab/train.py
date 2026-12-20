"""Fit a small event-gated network and replay sequential adaptation with rollback."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import experience,response,robot

SEED = 51041
STREAM = ('archive','v49_low','v49_high','v50_low','v50_high')
LIMIT = dict(mm=.10,deg=.18,brier=.025)
BUFFER = 192


def initialize():
    rng = np.random.default_rng(SEED)
    return {name:(rng.normal(0,.16 if name=='w' else .04,size=shape) if len(shape)==2
                  else np.zeros(shape)) for name,shape in response.SHAPES.items()}


def gradient(net,x,y,event):
    """Huber pose error through a soft mixture plus supervised event cross entropy."""
    h,p,experts = response.forward(net,x)
    predicted = (experts*p[:,:,None]).sum(1)
    residual = predicted-y/response.SCALE
    slope = residual.clip(-1.,1.)
    derivative = np.einsum('nij,nj->ni',experts-predicted[:,None],slope)*p
    derivative += .35*(p-np.eye(3)[event])
    delta = np.column_stack([derivative,(p[:,:,None]*slope[:,None]).reshape(len(p),9)])/len(x)
    hidden = (1.-h*h)*(delta@net['v'].T)
    return dict(w=x.T@hidden+.002*net['w'],b=hidden.sum(0),
                v=h.T@delta+.002*net['v'],c=delta.sum(0))


def update(before,data,current,memory,step):
    rng = np.random.default_rng(SEED+step)
    net = {k:v.copy() for k,v in before.items()}
    m,v = ({k:np.zeros_like(a) for k,a in net.items()} for _ in range(2))
    n = 460 if step==0 else 96
    for t in range(1,n+1):
        ids = rng.choice(current,32)
        if len(memory):
            ids[8:] = rng.choice(memory,24)
        g = gradient(net,data['x'][ids],data['y'][ids],data['event'][ids])
        lr = (.004 if step==0 else .0015)*(.2+.8*(1.-t/n))
        for k in net:
            m[k] = .9*m[k]+.1*g[k]
            v[k] = .999*v[k]+.001*g[k]**2
            net[k] -= lr*(m[k]/(1.-.9**t))/(np.sqrt(v[k]/(1.-.999**t))+1.e-8)
    return net,n


def evaluate(net,data,ids):
    if not len(ids):
        raise ValueError('Empty evaluation')
    x,y,events = (data[k][ids] for k in ('x','y','event'))
    p,d = response.predict(net,x,np.tile(np.eye(2),(len(ids),1,1)),'full')
    return dict(n=len(ids),mm=float(1000*np.linalg.norm(y[:,:2]-d[:,:2],axis=1).mean()),
                deg=float(np.rad2deg(abs(response.wrap(y[:,2]-d[:,2]))).mean()),
                accuracy=float((p.argmax(1)==events).mean()),
                brier=float(np.mean(((p-np.eye(3)[events])**2).sum(1))),
                base_mm=float(1000*np.linalg.norm(y[:,:2],axis=1).mean()),
                base_deg=float(np.rad2deg(abs(y[:,2])).mean()))


def losses(a):
    return a['mm']/4.+a['deg']/8.+a['brier']


def regressions(candidate,anchor):
    return [k for k,v in LIMIT.items() if not np.isfinite(candidate[k]) or candidate[k]>anchor[k]+v]


def gate(old,candidate,anchor,current,proposed):
    issues = []
    for name,group in [('archive',anchor),('deployed',old)]:
        issues += [name+'_'+key for key in regressions(candidate,group)]
    if not np.isfinite(losses(proposed)) or losses(proposed)>losses(current):
        issues.append('validation_loss')
    return issues


def fit(data,replay):
    roles = data['role']
    val,retain = [np.flatnonzero(roles==k) for k in ('validation','retention')]
    pool,log = [],[]
    net = initialize()
    priorities = np.random.default_rng(SEED+60).random(len(roles))
    for step,key in enumerate(STREAM):
        ids = np.flatnonzero(roles==key)
        if not len(ids):
            raise ValueError(f'Missing session {key}')
        memory = np.array(pool,dtype=int)
        if np.intersect1d(memory,np.r_[ids,val,retain]).size:
            raise ValueError('Experience leak')
        new,steps = update(net,data,ids,memory,step)
        old_loss,new_loss = [evaluate(q,data,retain) for q in (net,new)]
        current,proposed = [evaluate(q,data,val) for q in (net,new)]
        if step==0:
            anchor = new_loss
            reasons = []
        else:
            reasons = gate(old_loss,new_loss,anchor,current,proposed)
        if not reasons:
            net = new
        log.append(dict(session=key,examples=len(ids),replay=len(memory),optimizer_steps=steps,
                        rollback=bool(reasons),reasons=reasons,retention_before=old_loss,
                        retention_candidate=new_loss,validation_before=current,validation_candidate=proposed,
                        deployed_retention=evaluate(net,data,retain),deployed_validation=evaluate(net,data,val)))
        if replay:
            pool = sorted(pool+list(ids),key=lambda i:priorities[i])[:BUFFER]
    prior = np.bincount(data['event'][np.isin(roles,STREAM)],minlength=3)+1.
    return dict(**net,prior=prior/prior.sum()),log


def train(dst,publish=False):
    if publish and dst.exists():
        raise FileExistsError(dst)
    counts = robot.independence()
    data,inputs = experience.build()
    report = dict(seed=SEED,buffer=BUFFER,limits=LIMIT,layouts=counts,
                  inputs=inputs,roles={},training={})
    for name in sorted(set(data['role'])):
        ix = data['role']==name
        report['roles'][name] = dict(actions=int(ix.sum()),classes=np.bincount(
            data['event'][ix],minlength=3).tolist())
    checkpoint = {}
    for name in response.VARIANTS:
        params,history = fit(data,name=='full')
        checkpoint.update({name+'_'+k:v for k,v in params.items()})
        report['training'][name] = history
        for record in history:
            print(name,record['session'],record['reasons'],record['deployed_validation'])
    if publish:
        dst.mkdir(parents=True)
        np.savez_compressed(dst/'weights.npz',**checkpoint)
        np.savez_compressed(dst/'examples.npz',**data)
    for file,values in [('weights',checkpoint),('examples',data)]:
        path = dst/(file+'.npz')
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!=set(values):
                raise ValueError('Archive fields')
            for key,v in values.items():
                if v.dtype.kind=='f':
                    np.testing.assert_allclose(z[key],v,rtol=1.e-5,atol=1.e-7)
                else:
                    np.testing.assert_array_equal(z[key],v)
        report[file+'_sha256'] = digest(path)
    if publish:
        save(dst/'training.json',report)
    else:
        compare(report,read(dst/'training.json'),'V51 training')
    response.load(dst/'weights.npz')
    return report


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=robot.MODEL.parent)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    print(json.dumps(train(args.out,args.publish)['roles'],indent=2))
