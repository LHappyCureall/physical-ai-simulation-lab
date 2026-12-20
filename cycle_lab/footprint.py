"""Offline yaw diagnostic. Learn the lever arm from the scanned target silhouette."""
from argparse import ArgumentParser
import numpy as np
import torch
from torch import nn

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from pose_lab.geometry import CELL,PADDLE
from unified_lab.arm_score import _scan
from . import robot,world

DIR = robot.WORLD.parent
PARAMS = DIR/'footprint.npz'


def shape(folder):
    tiles = _scan(folder/'scan.npz',read(folder/'manifest.json')['scan_sha256'])[2][0]
    if not 1<=len(tiles)<=7:
        raise ValueError('Invalid tile count')
    return np.vstack((tiles,np.full((7-len(tiles),2),np.nan)))


def aim(tiles,heading,front,side,paddle):
    """Softly assign the first tile hit by the swept axis-aligned paddle."""
    c,s = heading.cos(),heading.sin()
    rot = torch.stack([c,s,-s,c],dim=-1).view(-1,2,2)
    centers = tiles.nan_to_num()@rot
    normal = (centers*front[:,None]).sum(-1)
    cross = (centers*side[:,None]).sum(-1)
    width = .5*(PADDLE[0]*side[:,0].abs()+PADDLE[1]*side[:,1].abs())
    extent = .5*CELL*(front[:,None,:]*rot).sum(-1).abs().sum(-1)
    # The half extent of a square is identical along orthogonal axes.
    excess = ((cross-paddle[:,None]).abs()-(width+extent)[:,None]).relu()
    logits = ((-normal-3.*excess)/.006).masked_fill(tiles[:,:,0].isnan(),-torch.inf)
    weight = logits.softmax(-1)
    mean = world.dot(cross,weight)
    spread = world.dot((cross-mean[:,None]).square(),weight)
    return mean,world.dot(normal,weight)-extent,spread,world.dot(excess,weight)


class Footprint(nn.Module):
    def __init__(self):
        super().__init__()
        self.law = nn.Parameter(torch.zeros(4))
        self.response = nn.Sequential(nn.Linear(16,20),nn.Tanh(),nn.Linear(20,1))

    def forward(self,obs,u,guide,props,tiles,geometry=True):
        mu,mass,impulse = props.unbind(1)
        prev = obs[:,0]
        twist = torch.zeros_like(mu)
        steps = []
        for command,path in zip(u.unbind(1),guide.unbind(1)):
            move = command[:,2:4]-command[:,:2]
            length = move.norm(dim=-1)
            front = move/length[:,None].clamp_min(.0001)
            side = torch.stack((-front[:,1],front[:,0]),-1)
            lever = world.dot(command[:,:2]-prev[:,:2],side)
            start = world.yaw(prev[:,3:])
            q = path[:,0,3:]
            base = world.yaw(q)
            turn = base-start
            if geometry:
                center,depth,spread,miss = aim(tiles,start+twist,front,side,lever)
            else:
                center,depth,spread,miss = lever,0.*lever-.039,0.*lever,0.*lever
            r = (.70*center+.30*lever).clamp(-.07,.07)
            drive = world.dot(command[:,2:4]-prev[:,:2],front)-depth
            speed = (drive/command[:,4]).clamp(0.,.36)*torch.exp(-100.*miss)
            vn,vt,w = world.contact(speed,r,mu,mass,self.law)
            offset = path[:,0,:2]-prev[:,:2]
            signed = torch.stack([turn.sin()*2,world.dot(offset,side)*40,lever*24,
                                  center*24,vt*13,w*.28,twist*4],-1)
            scale = torch.stack([turn.cos(),world.dot(offset,front)*14,depth*18,
                                 (mu-.30)*5,(mass-.22)*9,impulse*4,spread*1800,
                                 miss*50,vn*4],-1)
            def network(x):
                return self.response(torch.cat([x,scale],-1).clamp(-3.,3.)).squeeze(-1)
            # Reflection along the stroke must reverse the yaw increment.
            twist = (.92*twist+.12*(network(signed)-network(-signed)).tanh()+.009*w).clamp(-.54,.54)
            half = (base+twist)*.5
            zero = torch.zeros_like(half)
            steps.append(torch.stack((zero,zero,half.sin(),half.cos()),-1))
            prev = path[:,0]
        return torch.stack(steps,1)


def distance(q,truth):
    q = torch.nn.functional.normalize(q,dim=-1)
    truth = torch.nn.functional.normalize(truth,dim=-1)
    return torch.rad2deg(2*torch.acos(world.dot(q,truth).abs().clamp(max=1.)))


def fit(data,idx,geometry):
    torch.manual_seed(70069)
    net = Footprint().double()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.008,weight_decay=.01)
    s,u,p,props,tiles,truth,h = (x[idx] for x in data)
    valid = (h[:,None]>torch.arange(4)).double()
    weight = valid/valid.sum(0)
    log = []
    for epoch in range(100):
        optimizer.zero_grad()
        pred = net(s,u,p,props,tiles,geometry)
        cosine = world.dot(pred,truth)
        loss = (((1.-cosine.square()).clamp_min(0.)+.0006).sqrt()*weight).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if epoch in (0,24,49,74,99):
            log.append(dict(epoch=epoch+1,loss=float(loss.detach()),grad=float(net.law.grad.norm())))
    return net,log


@torch.no_grad()
def evaluate(data,nets):
    s,u,p,props,tiles,truth,h = data
    q = {'frozen':p[:,:,0,3:],
         'joint':world.load()(s,u,p,props)[:,:,2:6]}
    for key,net in nets.items():
        q[key] = net(s,u,p,props,tiles,key=='scanned')
    err = {k:distance(v,truth) for k,v in q.items()}
    result = []
    for j in range(4):
        values = {k:v[h>j,j].numpy() for k,v in err.items()}
        if not len(values['scanned']):
            result.append(dict(n=0))
            continue
        delta = values['scanned']-values['centerline']
        result.append(dict(n=len(delta),mean_deg={k:float(v.mean()) for k,v in values.items()},
                           better_than_centerline=int((delta<0.).sum()),
                           paired_mean_delta_deg=float(delta.mean())))
    return result


def train(publish):
    path = DIR/'footprint.json'
    if publish and (PARAMS.exists() or path.exists()):
        raise FileExistsError(PARAMS)
    scans = {}
    with np.load(DIR/'windows.npz',allow_pickle=False) as z:
        for key in z['key']:
            name,split,_ = key.split('/')
            if (name,split) not in scans:
                scans[name,split] = shape(robot.ROOT.parent/name/'paired'/split)
        cells = np.stack([scans[tuple(k.split('/')[:2])] for k in z['key']])
        data = [torch.as_tensor(v,dtype=torch.double) for v in
                [z['obs'],z['commands'],z['guide'],z['props'],cells,z['actual'][:,:,0,3:],z['h']]]
        idx = torch.tensor(z['train'])
    nets,log = {},{}
    for key in ('centerline','scanned'):
        nets[key],log[key] = fit(data,idx,key=='scanned')
    arrays = {key+'.'+k:v.numpy() for key,net in nets.items() for k,v in net.state_dict().items()}
    if publish:
        np.savez_compressed(PARAMS,**arrays)
    else:
        with np.load(PARAMS,allow_pickle=False) as z:
            for k,v in arrays.items():
                np.testing.assert_allclose(z[k],v,atol=1.e-7,rtol=0.)
    info = dict(source=digest(DIR/'windows.npz'),weights=digest(PARAMS),seed=70069,curves=log,
                historical=evaluate([x[~idx] for x in data],nets))
    if publish:
        save(path,info)
    else:
        compare(info,read(path),'footprint')
    print(info['historical'])


if __name__=='__main__':
    torch.set_num_threads(1)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    train(**vars(cli.parse_args()))
