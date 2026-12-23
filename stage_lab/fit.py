"""Fit joint contact and recurrent residual on pre-V73 executions only."""
from argparse import ArgumentParser
import numpy as np
import torch
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read
from . import robot, world


def dataset():
    folder = robot.WORLD.parent
    if digest(folder/'windows.npz')!=read(folder/'windows.json')['windows']:
        raise ValueError('Changed windows')
    with np.load(folder/'windows.npz',allow_pickle=False) as z:
        return [torch.tensor(z[k],dtype=torch.double) for k in
                ('obs','commands','guide','props','tiles','count','momentum','actual','h')],torch.tensor(z['train'])


def errors(out,guide,actual):
    pos = (guide[:,:,0,:2]+out[:,:,:2]-actual[:,:,0,:2])*1000
    dp = world.dot(out[:,:,2:6],torch.nn.functional.normalize(actual[:,:,0,3:],dim=-1)).abs().clamp(max=1.)
    return pos.square().sum(-1),1.-dp.square()


@torch.no_grad()
def report(net,data,**opts):
    obs,commands,guide,props,tiles,count,L,actual,h = data
    if net is None:
        raw = guide[:,:,0,3:]
        zero = raw[:,:,:1]*0
        out = torch.cat((zero,zero,raw,zero),-1)
    else:
        out = net(obs,commands,guide,props,tiles,count,**opts)
    dist,ang = errors(out,guide,actual)
    return [dict(n=int((h>j).sum()),so3=float(torch.rad2deg(2*ang[h>j,j].sqrt().asin()).mean()),
                 xy_mm=float(dist[h>j,j].sqrt().mean()),
                 momentum_mNs_m=None if net is None else float((out[:,:,7:]-L)[h>j,j].norm(dim=1).mean()*1000)) for j in range(4)]


def fit(fit_data,epochs,*,solver=True,momentum=True):
    torch.manual_seed(74075)
    net = world.World().double()
    optim = torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.005)
    obs,commands,guide,props,tiles,count,L,actual,h = fit_data
    w = (torch.arange(4)<h[:,None])*torch.tensor([1.,1.5,2.,3.])
    w = w/w.sum(0)
    log = []
    for k in range(epochs):
        optim.zero_grad()
        out = net(obs,commands,guide,props,tiles,count,solver=solver)
        pos,angle = errors(out,guide,actual)
        loss = (w*((1+pos/36).sqrt()+(1+angle/.003).sqrt())).mean()*len(h)
        if momentum:
            diff = (out[:,:,7:]-L)*2000
            loss = loss+.24*(w*(1.+diff.square().sum(-1)).sqrt()).sum()
        loss.backward()
        if k==0 or (k+1)%25==0 or k+1==epochs:
            print(k+1,float(loss.detach()),flush=True)
            log.append([k+1,float(loss.detach()),float(net.law.grad.norm()) if solver else 0.])
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optim.step()
    return net,log


def train(publish=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data,mask = dataset()
    train,hold = ([t[idx] for t in data] for idx in [mask,~mask])
    dest = robot.WORLD
    path = dest.parent/'fit.json'
    if publish and (dest.exists() or path.exists()):
        raise FileExistsError(dest)
    scores = dict(guide=report(None,hold))
    epochs = 85
    for key,opts in [('joint',{}),('no_solver',dict(solver=False)),('no_momentum_loss',dict(momentum=False))]:
        net,log = fit(train,epochs,**opts)
        scores[key] = dict(log=log,law=net.law.tolist(),hold=report(net,hold,solver=opts.get("solver",True)))
        print(key,scores[key],flush=True)
        if key=='joint':
            if publish:
                np.savez_compressed(dest,**{k:v.numpy() for k,v in net.state_dict().items()})
            else:
                for x,y in zip(net.parameters(),world.load().parameters()):
                    torch.testing.assert_close(x,y,rtol=0,atol=1.e-7)
    result = dict(epochs=epochs,seed=74075,scores=scores,weights=digest(dest),source=digest(dest.parent/'windows.npz'))
    if publish:
        save(path,result)
    else:
        from pose_lab.audit import compare
        compare(result,read(path),'fit')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    train(**vars(cli.parse_args()))
