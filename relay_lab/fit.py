"""Fit V90 using prior commands through V84 and evaluate on the complete V88 cohort."""
from argparse import ArgumentParser

import numpy as np
import torch

from bound_lab.fit import FIELDS, INPUTS, subset, angle_loss, degrees
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from recovery_lab import robot as previous
from recovery_lab.fit import reverse, metrics
from . import world
from .windows import DIR,HISTORY


DEST = DIR/'weights.npz'
SEED = 90041
EPOCHS = (20,40,60,80,100)
GAINS = (.25,.5,1.)
THRESHOLDS = (.0,.4,.8,1.2)


def dataset():
    if digest(DIR/'windows.npz')!=read(DIR/'windows.json')['windows']:
        raise ValueError('Historical windows were modified')
    with np.load(DIR/'windows.npz',allow_pickle=False) as z:
        keys,train = z['key'],z['train']
        hold = np.char.startswith(keys,'recovery/')
        val = z['calibration']
        for key,flag in zip(keys,train,strict=True):
            group,_,i = key.split('/')
            if group not in HISTORY or flag!=(group!='recovery' and int(i)<(46 if group=='terminal' else 22)):
                raise ValueError('Unexpected layout group')
        np.testing.assert_array_equal(val,~hold&~train)
        masks = dict(calibration=val,train=train,hold=hold)
        return {k:torch.as_tensor(z[k],dtype=torch.double) for k in FIELDS},masks


@torch.no_grad()
def prepare(data):
    x = [data[k] for k in INPUTS]
    base,detail = world.load(previous.WORLD)(*x,details=True)
    return base,world.features(x,base,detail),detail


def objective(data,pred,aux,*,event=True):
    valid = torch.arange(4)<data['h'][:,None]
    w = valid/valid.sum(0).clamp_min(1)
    angle = angle_loss(pred[:,:,2:6],data['actual'][:,:,0,3:])
    pose = (1.+angle/.003).sqrt()-1.+angle*14.
    trace = data['trace']
    peak = data['momentum'][:,:,2]
    truth = trace[:,:,8:11]
    reversal = reverse(peak[...,None],truth)
    robust = lambda x:(1.+x.square()).sqrt()-1.
    spin = robust((pred[:,:,9]-peak)/.0005)
    tail = robust((aux['tail']-truth)/.00042).mean(-1)
    increments = robust((aux['inc']-data['balance'])/.00048).mean((-1,-2))
    loss = pose+.18*spin+.38*tail+.20*increments
    if event:
        positives = (valid[...,None]&reversal).sum((0,1)).clamp_min(1)
        weight = (valid.sum()-positives)/positives
        classification = torch.nn.functional.binary_cross_entropy_with_logits(
            aux['phase_logits'],reversal.double(),pos_weight=weight,reduction='none')
        loss = loss+.18*classification.mean(-1)+.15*reversal[...,2]*tail
    loss = loss*(1.+.2*((trace[:,:,1]>0).int().cumsum(1)>=2))
    return (loss*w).sum()/4


def fit(data,epochs,*,balance=True,event=True,history=True,callback=None):
    torch.manual_seed(SEED)
    net = world.World().double()
    net.prior.load_state_dict(world.load(previous.WORLD).state_dict())
    net.gain.fill_(1.)
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                                  lr=.0035,weight_decay=.015)
    base,signals,_ = prepare(data)
    log = []
    for epoch in range(1,epochs+1):
        optimizer.zero_grad()
        pred,aux = net.evolve(base,signals,balance=balance,event=event,history=history)
        loss = objective(data,pred,aux,event=event)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if epoch==1 or epoch%20==0 or epoch==epochs:
            log.append([epoch,float(loss.detach()),float(grad)])
        if callback and epoch in EPOCHS:
            callback(net,epoch)
    return net.eval(),log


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
        net.threshold.fill_(.50)
        print('inner',min(grid,key=lambda r:r['criterion']),flush=True)
    fit(inner,max(EPOCHS),callback=test)
    return min(grid,key=lambda r:r['criterion']),grid


def variants(train,selected):
    for name,opts in [('joint',{}),('no_event',dict(event=False)),('unconstrained',dict(balance=False)),
                      ('no_memory',dict(history=False))]:
        net,log = fit(train,selected['epoch'],**opts)
        net.gain.fill_(selected['gain'])
        net.threshold.fill_(selected['threshold'])
        yield name,net,log


def run_variant(name,model,base,signals):
    return model.evolve(base,signals,balance=name!='unconstrained',event=name!='no_event',
                        history=name!='no_memory')


def train(publish=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data,masks = dataset()
    dest,path = DEST,DIR/'fit.json'
    if publish and (dest.exists() or path.exists()):
        raise FileExistsError(dest)
    selected,grid = choose(subset(data,masks['train']),subset(data,masks['calibration']))
    train,hold = (subset(data,masks[k]) for k in ('train','hold'))
    base,signals,detail = prepare(hold)
    scores = dict(v86=metrics(hold,base,detail))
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
                  frozen=digest(previous.WORLD))
    if publish:
        save(path,result)
    else:
        compare(result,read(path),'V90 reproduction')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    train(**vars(cli.parse_args()))
