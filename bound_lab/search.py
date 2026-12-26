"""Physics-based reverse reachability in a bounded V84 search."""
import numpy as np
from cycle_lab import library
from cycle_lab.search import initialize,screen
from clearance_lab.search import Strategy as Adaptive
from terminal_lab.backward import sample
from stage_lab import backward as stage
from stage_lab.search import Strategy as Staging

from . import backward


class Strategy(Staging):
    def initial(self,geometry,cache,cap):
        # Preserve the V76 generators in every arm, then add inverse-drive proposals.
        u,body = Adaptive.initial(self,geometry,cache,cap)
        source = np.zeros(len(u),int)
        self.travel = cache['drive']
        def append(a,labels,index):
            nonlocal u,body,source
            u = np.vstack((u,a))
            body = np.r_[body,np.broadcast_to(labels,len(a)).astype(int)]
            source = np.r_[source,np.full(len(a),index,int)]
        if self.active:
            append(library.propose(cache['strokes'],self.s,self.o,self.g,self.mu,geometry,self.left==1),0,1)
        if self.inverse:
            via,aside,labels = stage.propose(self.s,self.o,self.g,geometry,self.layout,self.left)
            append(via,0,2)
            append(aside,labels,3)
        elif self.left==1:
            from reach_lab import contact
            p = self.s[0,:2]
            d = self.g-p
            turns = np.deg2rad(np.repeat([0,-8,8,-18,18],7))
            offsets = np.tile([0,.008,-.008,.018,-.018,.028,-.028],5)
            rays,ok = contact.rays(geometry,p,np.arctan2(*d[::-1])+turns,offsets,
                np.linalg.norm(d)*np.cos(turns)+.004+.005*self.terminal.mu)
            append(rays[ok],0,5)
        if self.mode!='noreach':
            rays = backward.invert(self.travel,self.s,self.g,self.mu,.23,geometry,self.o)
            append(rays,0,4)
        counts = np.bincount(source,minlength=6)
        if len(u) and self.mode!='norisk':
            gap = backward.margins(geometry,u[:,:2])
            keep = gap>=.006
            if not keep.any():
                keep[gap.argmax()] = True
            u,body,source = u[keep],body[keep],source[keep]
        self.stats = dict(gpu=cache['device']=='cuda',generated=int(counts[1]),screened=len(u),
            kept=len(u),fork=False,tested_children=0,rotation=self.mode!='noworld',
            backward=self.inverse,budget_level=self.level,staging_rays=int(counts[2]),
            move_rays=int(counts[3]),drive_rays=int(counts[4]),unsafe_removed=int(counts.sum()-len(u)))
        if not len(u):
            return u,body
        value = screen(self.s,self.g,u,self.mu,cache['device'])
        order = np.argsort(value,kind='stable')
        quota = {'light':(14,23),'normal':(16,26),'deep':(18,30)}[self.level][int(cap==1)]
        targets = np.flatnonzero(body==0)
        ids = set(sample(np.flatnonzero(body!=0),4 if self.inverse else 3))
        limit = len(ids)+quota
        ids.update(sample(targets,quota//3))
        ids.update(order[source[order]==1][:2])
        ids.update(np.flatnonzero(source==2)[:3])
        ids.update(np.flatnonzero(source==4)[:4])
        for i in order:
            if len(ids)>=limit:
                break
            if body[i]==0:
                ids.add(i)
        take = np.array(sorted(ids),int)
        self.stats['kept'] = len(take)
        return u[take],body[take]

    def reviews(self,cap,depth):
        if cap==1:
            return 4 if self.level=='deep' else 3
        return (2,2,1,1)[depth-1]

    def children(self,*args):
        result = super().children(*args)
        if result is None:
            return None
        u,parents = result
        idx = sample(np.arange(len(u)),9 if args[-1]==2 else 5)
        keep = [parents[i] for i in idx]
        if self.terminal:
            self.terminal.parents = len(set(keep))
        return u[idx],keep
