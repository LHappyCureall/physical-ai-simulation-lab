"""Fit V82 on earlier executions only. Select damping with an inner layout split."""
from argparse import ArgumentParser
import numpy as np
import torch
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from . import robot,world
from .windows import DIR,INPUTS,OUTPUTS,HISTORY

SEED = 82081
EPOCHS = (20,40,60,80,100)
GAINS = (.25,.5,.75,1.)
FIELDS = INPUTS+OUTPUTS+('trace','balance')


def dataset():
    if digest(DIR/'windows.npz')!=read(DIR/'windows.json')['windows']:
        raise ValueError('Historical windows were modified')
    with np.load(DIR/'windows.npz',allow_pickle=False) as z:
        keys,train = z['key'],z['train']
        for key,flag in zip(keys,train):
            group,_,i = key.split('/')
            if group not in HISTORY or flag!=(int(i)<(46 if group=='terminal' else 22)):
                raise ValueError('Unexpected layout group')
        val = np.asarray([int(key.split('/')[-1])%5==0 for key in keys])
        masks = dict(inner=train&~val,calibration=train&val,train=train,hold=~train)
        return {k:torch.tensor(z[k],dtype=torch.double) for k in FIELDS},masks


def subset(data,mask):
    return {k:t[mask] for k,t in data.items()}


def prepare(data):
    x = [data[k] for k in INPUTS]
    with torch.no_grad():
        base = world.load(robot.v80.WORLD)(*x)
    return base,world.describe(*x,base)


def angle_loss(q,truth):
    unit = torch.nn.functional.normalize(truth,dim=-1)
    return (1.-world.dot(q,unit).square()).clamp(0.,1.)


def degrees(q,truth):
    return torch.rad2deg(2*angle_loss(q,truth).sqrt().asin())


def objective(data,pred,aux,*,curves=True):
    valid = torch.arange(4)<data['h'][:,None]
    w = valid/valid.sum(0).clamp_min(1)
    angle = angle_loss(pred[:,:,2:6],data['actual'][:,:,0,3:])
    robust = lambda x: (1.+x.square()).sqrt()-1.
    # Smooth for small angles, with an extra quadratic charge for the long tail.
    err = (1.+angle/.003).sqrt()-1.+angle*12.
    if curves:
        trace = data['trace']
        peak = data['momentum'][:,:,2]
        truth = trace[:,:,8:11]
        reversal = ((peak[...,None]*truth<0)&(truth.abs()>.00005)&(peak[...,None].abs()>.00005))
        # Reverse-spin samples get extra mass only in the training loss.
        spin = robust((pred[:,:,9]-peak)/.0006)
        tail = (robust((aux['tail']-truth)/.00045)*(1.+1.7*reversal)).mean(-1)
        impulses = robust((aux['inc']-data['balance'])/.00048).mean((-1,-2))
        turn = robust((aux['spin']-trace[:,:,11])/.35)
        err = err+.22*spin+.40*tail+.22*impulses+.12*turn
        err = err*(1.+.20*((trace[:,:,1]>0).int().cumsum(1)>=2))
    return (err*w).sum()/4


def fit(data,epochs,*,curves=True,balance=True,history=True,callback=None):
    torch.manual_seed(SEED)
    net = world.World().double()
    net.prior.load_state_dict(world.load(robot.v80.WORLD).state_dict())
    net.gain.fill_(1.)
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                                  lr=.004,weight_decay=.012)
    base,features = prepare(data)
    log = []
    for epoch in range(1,epochs+1):
        optimizer.zero_grad()
        pred,aux = net.evolve(base,features,balance=balance,history=history)
        loss = objective(data,pred,aux,curves=curves)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if epoch==1 or epoch%20==0 or epoch==epochs:
            log.append([epoch,float(loss.detach()),float(grad)])
        if callback and epoch in EPOCHS:
            callback(net,epoch)
    return net.eval(),log


def stats(values):
    return dict(mean=float(values.mean()),p90=float(np.quantile(values,.9)),p95=float(np.quantile(values,.95)))


@torch.no_grad()
def metrics(data,output,aux=None):
    angle = degrees(output[:,:,2:6],data['actual'][:,:,0,3:]).numpy()
    xy = (data['guide'][:,:,0,:2]+output[:,:,:2]-data['actual'][:,:,0,:2]).norm(dim=-1)*1000.
    events = (data['trace'][:,:,1]>0).int().cumsum(1)
    result = []
    for h in range(4):
        mask = data['h']>h
        active = mask&(events[:,h]>=2)
        row = dict(n=int(mask.sum()),so3_deg=stats(angle[mask,h]),
                   xy_mm=float(xy[mask,h].mean()),multi_n=int(active.sum()))
        if active.any():
            row['multi_deg'] = stats(angle[active,h])
        if output.shape[-1]>=10:
            row['peak_L_error'] = float((output[mask,h,7:10]-data['momentum'][mask,h]).norm(dim=-1).mean()*1000.)
        if aux is not None:
            truth = data['trace'][mask,h,8:11]
            row['tail_mae'] = float((aux['tail'][mask,h]-truth).abs().mean()*1000.)
            row['balance_mae'] = ((aux['inc'][mask,h]-data['balance'][mask,h]).abs().mean((0,1))*1000.).tolist()
            inc = aux['inc'][mask,h]
            row['defect_mae'] = float((inc[...,0]+inc[...,1]-inc[...,2]).abs().mean()*1000.)
        result.append(row)
    return result


def choose(inner,calibration):
    base,features = prepare(calibration)
    grid = []
    @torch.no_grad()
    def test(net,epoch):
        for gain in GAINS:
            net.gain.fill_(gain)
            output,_ = net.evolve(base,features)
            result = metrics(calibration,output)
            score = np.mean([r['so3_deg']['mean']+.2*r['so3_deg']['p90']+.06*r['so3_deg']['p95']
                             for r in result])
            grid.append(dict(epoch=epoch,gain=gain,criterion=float(score)))
        net.gain.fill_(1.)
        print('inner',min(grid,key=lambda r:r['criterion']),flush=True)
    fit(inner,max(EPOCHS),callback=test)
    return min(grid,key=lambda r:r['criterion']),grid


def baseline(data):
    q = data['guide'][:,:,0,3:]
    zeros = q[:,:,:2]*0.
    guide = torch.cat((zeros,q),-1)
    base,_ = prepare(data)
    return dict(guide=metrics(data,guide),v78=metrics(data,base))


def variants(train,selected):
    for name,opts in [('joint',{}),('no_curves',dict(curves=False)),('unconstrained',dict(balance=False)),
                      ('no_memory',dict(history=False))]:
        net,log = fit(train,selected['epoch'],**opts)
        net.gain.fill_(selected['gain'])
        yield name,net,log


def train(publish=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data,masks = dataset()
    dest,path = robot.WORLD,DIR/'fit.json'
    if publish and (dest.exists() or path.exists()):
        raise FileExistsError(dest)
    selected,grid = choose(subset(data,masks['inner']),subset(data,masks['calibration']))
    train,hold = (subset(data,masks[k]) for k in ('train','hold'))
    scores = baseline(hold)
    frozen = prepare(hold)
    logs = {}
    for name,net,log in variants(train,selected):
        with torch.no_grad():
            pred,aux = net.evolve(*frozen,balance=name!='unconstrained',history=name!='no_memory')
        scores[name] = metrics(hold,pred,aux)
        logs[name] = log
        print(name,scores[name][-1],flush=True)
        if name=='joint':
            if publish:
                np.savez_compressed(dest,**{k:v.numpy() for k,v in net.state_dict().items()})
            else:
                for x,y in zip(net.state_dict().values(),world.load().state_dict().values()):
                    torch.testing.assert_close(x,y,rtol=0.,atol=1.e-7)
    result = dict(seed=SEED,counts={k:int(v.sum()) for k,v in masks.items()},selection=selected,grid=grid,
                  scores=scores,logs=logs,weights=digest(dest),inputs=digest(DIR/'windows.npz'),
                  frozen=digest(robot.v80.WORLD))
    if publish:
        save(path,result)
    else:
        compare(result,read(path),'V82 reproduction')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    train(**vars(cli.parse_args()))
