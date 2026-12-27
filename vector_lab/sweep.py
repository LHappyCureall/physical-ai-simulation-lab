"""V103. Batched planar stroke dynamics for ranking before the V34 contact solver."""
import numpy as np
import torch

from reach_lab import contact


class Sweep:
    """One lane per action and friction/transfer hypothesis. All distances in meters."""
    def __init__(self,device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.gain = self.tensor([.78,.90,1.,1.06,1.12])
        self.index = torch.arange(3,device=self.device)

    def tensor(self,x):
        return torch.as_tensor(x,dtype=torch.float64,device=self.device)

    @torch.no_grad()
    def rollout(self,state,origin,goal,geometry,mu,moves,bodies):
        # Compute exact travel to first contact with the scanned compound in XY.
        start = moves[:,:2]
        ray = moves[:,2:4]-start
        length = np.linalg.norm(ray,axis=1)
        u = ray/length[:,None]
        entry,leave = contact.intervals(geometry,start,u)
        t = np.where(leave>=0.,entry,np.inf).min(2)[np.arange(len(moves)),bodies]
        if not np.all((t>=0.) & (t<=length)):
            raise ValueError('An unanchored stroke entered the GPU pool')
        lever = start-state[bodies,:2]
        offset = lever[:,0]*u[:,1]-lever[:,1]*u[:,0]
        # Parallel-axis split of effective translation and angular displacement.
        data = self.tensor(np.concatenate((state[:,:2].ravel(),goal,origin[1:,:2].ravel(),
                            np.column_stack((u,length-t,offset,bodies)).ravel())))
        xy,target,reset = data[:6].view(3,2),data[6:8],data[8:12].view(2,2)
        a = data[12:].view(-1,5)
        hit = a[:,4].long()
        focus = hit[:,None]==self.index
        slip = 1.+.40*(float(mu)-.32)
        travel = (a[:,2,None]*self.gain)/(slip+(a[:,3,None]/.036)**2)
        yaw = travel*a[:,3,None]/.036**2
        d = travel[:,:,None]*a[:,None,:2]
        # Approximate inter-body transfer by closest approach of the driven
        # center to each passive center, including the path before settling.
        gap = xy[None,:,:]-xy[hit][:,None,:]
        progress = (gap*a[:,None,:2]).sum(-1).clamp_min(0.)
        swept = torch.minimum(progress[:,None,:],travel[:,:,None])
        sep = gap[:,None,:,:]-swept[:,:,:,None]*a[:,None,None,:2]
        r = torch.linalg.vector_norm(sep,dim=-1).clamp_min(1.e-6)
        overlap = (.052-r).clamp_min(0.)*(~focus[:,None,:])
        shift = .64*overlap[:,:,:,None]*sep/r[:,:,:,None]
        step = d-shift.sum(2)
        end = xy+shift+step[:,:,None,:]*focus[:,None,:,None]
        miss = torch.linalg.vector_norm(end[:,:,0]-target,dim=-1)
        drift = torch.linalg.vector_norm(end[:,:,1:]-reset,dim=-1).amax(2)
        loss = miss+.32*drift+1.6*(drift-.014).clamp_min(0.)+.002*yaw.abs()
        score = .75*loss.mean(1)+.25*loss.amax(1)
        spread = miss.amax(1)-miss.amin(1)
        return torch.stack((score,spread,overlap.amax((1,2)),yaw[:,2]),1).cpu().numpy()

    def warmup(self):
        pose = np.zeros((3,7))
        pose[:,6] = 1.
        pose[:,:2] = [[.44,0.],[.56,.05],[.61,-.10]]
        g = contact.frame(pose,[np.zeros((1,2))]*3)
        cmd = np.tile([.37,0.,.50,0.,.44],(64,1))
        self.rollout(pose,pose,np.array([.56,0.]),g,.32,cmd,np.zeros(64,int))


def allocate(prediction,bodies,generated,side,depth,adaptive):
    """Choose work by forecast difficulty rather than nondeterministic elapsed time."""
    mm = np.rint(1.e5*prediction[:,:3]).astype(np.int64)
    order = np.argsort(mm[:,0],kind='stable')
    first = order[:8]
    uncertain = bool(np.median(mm[first,1])>=1800 or np.max(mm[first,2])>350)
    cap = (28+8*uncertain+8*(depth==1)) if adaptive else 40
    # Reserve contact diversity in addition to the low predicted loss tail.
    reserve = [0]
    for group,n in ((bodies>0,6),(generated,10),(side,6)):
        reserve.extend(order[group[order]][:n])
    # Uniform anchors preserve bypasses whose pay-off requires several pushes.
    reserve.extend(np.linspace(0,len(order)-1,7).round().astype(int))
    keep = list(dict.fromkeys([*reserve,*order]))[:cap]
    return np.sort(keep),cap,uncertain
