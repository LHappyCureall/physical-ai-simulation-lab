"""Fit V86 from past physical executions with evolution controls and an inner split."""
from argparse import ArgumentParser

import numpy as np
import torch

from bound_lab.fit import FIELDS, INPUTS, subset, angle_loss, degrees, metrics as inherited
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from . import robot,world
from .windows import DIR,HISTORY


SEED = 86041
EPOCHS = (20,40,60,80,100)
GAINS = (.25,.5,1.)
THRESHOLDS = (-.25,0.,.25,.50)


def dataset():
    if digest(DIR/'windows.npz')!=read(DIR/'windows.json')['windows']:
        raise ValueError('Historical windows were modified')
    with np.load(DIR/'windows.npz',allow_pickle=False) as z:
        keys,train = z['key'],z['train']
        for key,flag in zip(keys,train):
            group,_,i = key.split('/')
            if group not in HISTORY or flag!=(int(i)<(46 if group=='terminal' else 22)):
                raise ValueError('Unexpected layout group')
        # Unlike old archives, the new V84 layouts did not train the embedded V82 model.
        val = np.asarray([k.startswith('bound/') and int(k.split('/')[-1])%2==0 for k in keys])
        masks = dict(inner=train&~val,calibration=train&val,train=train,hold=~train)
        return {k:torch.as_tensor(z[k],dtype=torch.double) for k in FIELDS},masks


@torch.no_grad()
def prepare(data):
    x = [data[k] for k in INPUTS]
    base,detail = world.load(robot.v84.WORLD)(*x,details=True)
    return base,world.features(x,base,detail),detail


def reverse(peak,tail):
    return (peak*tail<0.)&(peak.abs()>.00005)&(tail.abs()>.00005)


def objective(data,pred,aux,*,event=True):
    valid = torch.arange(4)<data['h'][:,None]
    w = valid/valid.sum(0).clamp_min(1)
    angle = angle_loss(pred[:,:,2:6],data['actual'][:,:,0,3:])
    pose = (1.+angle/.003).sqrt()-1.+angle*14.
    trace = data['trace']
    peak = data['momentum'][:,:,2]
    truth = trace[:,:,8:11]
    reversal = reverse(peak,truth[...,2])
    robust = lambda x:(1.+x.square()).sqrt()-1.
    spin = robust((pred[:,:,9]-peak)/.0005)
    tail = robust((aux['tail']-truth)/.00042).mean(-1)
    increments = robust((aux['inc']-data['balance'])/.00048).mean((-1,-2))
    loss = pose+.18*spin+.38*tail+.20*increments
    if event:
        positives = (valid & reversal).sum().clamp_min(1)
        weight = (valid.sum()-positives)/positives
        classification = torch.nn.functional.binary_cross_entropy_with_logits(
            aux['score'],reversal.double(),pos_weight=weight,reduction='none')
        loss = loss+.19*classification+.12*reversal*tail
    loss = loss*(1.+.2*((trace[:,:,1]>0).int().cumsum(1)>=2))
    return (loss*w).sum()/4


def fit(data,epochs,*,balance=True,event=True,callback=None):
    torch.manual_seed(SEED)
    net = world.World().double()
    net.prior.load_state_dict(world.load(robot.v84.WORLD).state_dict())
    net.gain.fill_(1.)
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                                  lr=.0035,weight_decay=.015)
    base,signals,_ = prepare(data)
    log = []
    for epoch in range(1,epochs+1):
        optimizer.zero_grad()
        pred,aux = net.evolve(base,signals,balance=balance,event=event)
        loss = objective(data,pred,aux,event=event)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if epoch==1 or epoch%20==0 or epoch==epochs:
            log.append([epoch,float(loss.detach()),float(grad)])
        if callback and epoch in EPOCHS:
            callback(net,epoch)
    return net.eval(),log


@torch.no_grad()
def metrics(data,pred,aux):
    result = inherited(data,pred,aux)
    truth = reverse(data['momentum'][...,2],data['trace'][...,10])
    estimate = reverse(pred[...,9],aux['tail'][...,2])
    for j,row in enumerate(result):
        use = data['h']>j
        labels,guesses = truth[use,j],estimate[use,j]
        n,yes,hits = int(labels.sum()),int(guesses.sum()),int((labels&guesses).sum())
        row['reversal'] = dict(positive=n,predicted=yes,hits=hits,false_alarm=yes-hits,
                               f1=2.*hits/max(1,n+yes))
    return result


def choose(inner,calibration):
    base,signals,_ = prepare(calibration)
    grid = []
    @torch.no_grad()
    def test(net,epoch):
        for gain in GAINS:
            for threshold in THRESHOLDS:
                net.gain.fill_(gain)
                net.threshold.fill_(threshold)
                result = metrics(calibration,*net.evolve(base,signals))
                cost = np.mean([r['so3_deg']['mean']+.2*r['so3_deg']['p90']+.06*r['so3_deg']['p95']
                                +3.*r['tail_mae']-1.5*r['reversal']['f1'] for r in result])
                grid.append(dict(epoch=epoch,gain=gain,threshold=threshold,criterion=float(cost)))
        net.gain.fill_(1.)
        net.threshold.zero_()
        print('inner',min(grid,key=lambda r:r['criterion']),flush=True)
    fit(inner,max(EPOCHS),callback=test)
    return min(grid,key=lambda r:r['criterion']),grid


def variants(train,selected):
    for name,opts in [('joint',{}),('no_event',dict(event=False)),('unconstrained',dict(balance=False))]:
        net,log = fit(train,selected['epoch'],**opts)
        net.gain.fill_(selected['gain'])
        net.threshold.fill_(selected['threshold'])
        yield name,net,log


def run_variant(name,model,base,signals):
    return model.evolve(base,signals,balance=name!='unconstrained',event=name!='no_event')


def train(publish=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data,masks = dataset()
    dest,path = robot.WORLD,DIR/'fit.json'
    if publish and (dest.exists() or path.exists()):
        raise FileExistsError(dest)
    selected,grid = choose(subset(data,masks['inner']),subset(data,masks['calibration']))
    train,hold = (subset(data,masks[k]) for k in ('train','hold'))
    base,signals,detail = prepare(hold)
    scores = dict(v82=metrics(hold,base,detail))
    logs = {}
    for name,net,log in variants(train,selected):
        with torch.no_grad():
            pred,aux = run_variant(name,net,base,signals)
        scores[name] = metrics(hold,pred,aux)
        logs[name] = log
        print(name,scores[name][-1],flush=True)
        if name=='joint':
            if publish:
                np.savez_compressed(dest,**{k:v.numpy() for k,v in net.state_dict().items()})
            else:
                for k,v in world.load().state_dict().items():
                    torch.testing.assert_close(v,net.state_dict()[k],rtol=0.,atol=1.e-7)
    result = dict(seed=SEED,counts={k:int(v.sum()) for k,v in masks.items()},selection=selected,grid=grid,
                  scores=scores,logs=logs,weights=digest(dest),inputs=digest(DIR/'windows.npz'),
                  frozen=digest(robot.v84.WORLD))
    if publish:
        save(path,result)
    else:
        compare(result,read(path),'V86 reproduction')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    train(**vars(cli.parse_args()))
