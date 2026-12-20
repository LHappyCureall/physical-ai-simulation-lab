"""V62. Expand contacts along open target faces using the current RGB-D geometry."""
import numpy as np

from budget_lab.search import Strategy as Compact
from reach_lab import contact


def adaptive(state,reset,goal,geometry,mu,last):
    """Search off-axis chords, especially when a straight horizontal sweep is blocked."""
    p = state[0,:2]
    heading = goal-p
    dist = np.linalg.norm(heading)
    away = contact.away_from_neighbor(state,goal)
    drift = np.linalg.norm(state[1:,:2]-reset[1:,:2],axis=1).max()
    steer = heading+away*min(.006,.15*dist)*(1.+.6*(drift>.012))
    mid = np.arctan2(steer[1],steer[0])
    offsets = np.array([0.,-.010,.010,-.022,.022,-.033,.033])
    angles = np.deg2rad([0.,-9.,9.,-19.,19.,-32.,32.,-52.,52.])
    # When the back face is blocked, larger turns expose alternate side contacts.
    turn = np.repeat(angles,len(offsets)*2)
    lever = np.tile(np.repeat(offsets,2),len(angles))
    multiplier = np.tile([.96,1.09] if last else [.66,1.],len(lever)//2)
    drive = multiplier*dist*np.cos(turn)+.002+.005*mu
    cmd,ok = contact.rays(geometry,p,turn+mid,lever,drive)
    clear = contact.screen(geometry,cmd,.006)
    valid = np.flatnonzero(ok & clear)
    if not len(valid):
        return np.empty((0,5))
    # Favor near-goal directions but reserve a slot for every open heading.
    priority = np.abs(lever)+.024*np.abs(turn)
    by_side = []
    for a in angles:
        idx = valid[turn[valid]==a]
        if len(idx):
            by_side.append(idx[priority[idx].argmin()])
    slots = (20 if last else 9)+int(len(valid)<50)*4
    rest = np.setdiff1d(valid,by_side)
    take = min(len(rest),max(0,slots-len(by_side)))
    if take:
        by_side.extend(rest[np.linspace(0,len(rest)-1,take).round().astype(int)])
    return cmd[by_side]


class Strategy(Compact):
    def __init__(self,state,origin,goal,layout,remaining,mode,mu):
        super().__init__(state,origin,goal,layout,remaining,mode,mu)
        self.active = remaining<=2 and mode!='noexpand'
        self.added = 0

    def initial(self,geometry,cache,cap):
        u,bodies = super().initial(geometry,cache,cap)
        if not self.active:
            return u,bodies
        rays = adaptive(self.s,self.o,self.g,geometry,self.terminal.mu,self.left==1)
        self.added = len(rays)
        return np.vstack((u,rays)),np.r_[bodies,np.zeros(len(rays),int)]

    def reviews(self,cap,depth):
        # Spend a little more of the budget only at the last irreversible choice.
        if self.active and self.left==1:
            return 7
        return super().reviews(cap,depth)

    def settings(self):
        return dict(**super().settings(),adaptive=self.active,extra_rays=self.added)
