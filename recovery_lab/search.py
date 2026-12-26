"""Reserve reachable short strokes before an obstacle can exhaust the search."""
import numpy as np

from bound_lab import backward
from bound_lab.search import Strategy as Original, initialize
from reach_lab import contact


def probes(state,origin,goal,geometry,mu,left):
    """Generate safe staging and recovery strokes on measured contact rays.

    Motion endpoints and drive lengths are computed in the table frame, in m.
    These are proposals only. Each issued action must pass normal MPC checks.
    """
    point = state[0,:2]
    delta = goal-point
    dist = np.linalg.norm(delta)
    if dist < .0098:
        return np.empty((0,5))
    side = contact.away_from_neighbor(state,goal)
    mid = np.arctan2(delta[1],delta[0])
    sign = 1. if delta[0]*side[1]-delta[1]*side[0]>=0. else -1.
    early = left==4
    angles = [0,10,22,35,-12,-24] if early else [0,8,-8,20,-20,40,-40,64,-64,87,-87]
    widths = [0.,-.011,.011] if early else [0.,-.010,.010,-.024,.024]
    turn = np.deg2rad(sign*np.repeat(angles,len(widths)))
    lever = np.tile(widths,len(angles))
    u = np.column_stack((np.cos(mid+turn),np.sin(mid+turn)))
    entry = backward.encounter(geometry,u)
    # Restrict travel before the earliest expected collision. A second
    # drive family tries a useful partial step if the direct ray is blocked.
    budget = .017-np.linalg.norm(state[1:,:2]-origin[1:,:2],axis=1)
    cap = (entry+np.clip(1.15*budget,.002,.016)).min(1)
    nominal = dist*np.maximum(.1,np.cos(turn))+.003+.007*mu
    advance = np.minimum(nominal,cap)
    if early:
        short = np.minimum(.60*dist,cap)
    else:
        short = np.clip(.45*advance,.007,.016)
    travel = np.r_[advance,short].clip(.005,.119)
    rays,ok = contact.rays(geometry,point,mid+np.tile(turn,2),np.tile(lever,2),
                           travel,margin=.007)
    if not ok.any():
        return np.empty((0,5))
    axes,offset = np.tile(u,(2,1)),np.tile(lever,2)
    end = point+(travel-.003)[:,None]*axes
    loss = np.linalg.norm(end-goal,axis=1)+.16*abs(offset)
    loss += .46*np.maximum(0.,.084-np.linalg.norm(end[:,None]-state[None,1:,:2],axis=2).min(1))
    # Preserve one genuinely shorter option and multiple approach directions.
    chosen = []
    n = len(u)
    for mask in (np.arange(2*n)>=n, np.tile(turn*sign>.20,2), np.tile(turn*sign<-.10,2),
                 np.ones(2*n,bool), np.tile(abs(lever)>.009,2)):
        ids = np.flatnonzero(ok & mask)
        if len(ids):
            j = int(ids[loss[ids].argmin()])
            chosen.append(j)
            ok &= np.linalg.norm(rays[:,:4]-rays[j,:4],axis=1)>.003
    return rays[chosen]


class Strategy(Original):
    def initial(self,geometry,cache,cap):
        u,body = super().initial(geometry,cache,cap)
        early = self.left==4
        enabled = self.mode!=('nosafe' if early else 'norecover')
        extra = probes(self.s,self.o,self.g,geometry,self.mu,self.left) if enabled else np.empty((0,5))
        if len(u) and len(extra):
            distance = np.linalg.norm(u[None,:,:4]-extra[:,None,:4],axis=2)
            extra = extra[distance.min(1)>.001]
        safe,restore = (extra.tolist(),[]) if early else ([],extra.tolist())
        self.stats.update(safe_rays=len(safe), recovery_rays=len(restore),
                          safe_proposals=safe,recovery_proposals=restore)
        self.stats['screened'] += len(extra)
        # At most three extra coarse solves net. Reserve the rest by replacing
        # redundant target lanes, never an obstacle move or the first warm start.
        if len(extra)>3 and len(u)>8:
            tail = np.flatnonzero(body==0)[1:]
            if len(tail):
                keep = np.ones(len(u),bool)
                keep[tail[-(len(extra)-3):]] = False
                u,body = u[keep],body[keep]
        self.stats['kept'] = len(u)+len(extra)
        return np.vstack((u,extra)),np.r_[body,np.zeros(len(extra),int)]

    def advice(self,u,end,q,cache):
        adjust,recovery,raw = super().advice(u,end,q,cache)
        # Before the expensive five-hypothesis review, discourage coarse
        # predictions with very little reserve left on push two.
        if self.left==4 and self.mode!='nosafe':
            moved = np.linalg.norm(end[:,1:,:2]-self.o[1:,:2],axis=2).max(1)
            adjust = adjust+.70*np.clip(moved-.011,0.,.009)
        return adjust,recovery,raw
