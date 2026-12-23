"""Two layers of inverse contact access before a terminal sweep."""
import numpy as np
from reach_lab import contact
from sequence_lab.actions import focus
from terminal_lab.backward import sample


def lanes(state,goal,layout):
    """Count geometrically valid target-first sweeps at a predicted orientation."""
    p = state[0,:2]
    d = goal-p
    turn = np.deg2rad(np.repeat([-28,-16,-7,0,7,16,28],5))
    drive = np.linalg.norm(d)*np.cos(turn)+.004
    _,ok = contact.rays(contact.frame(state,layout),p,np.arctan2(d[1],d[0])+turn,
                        np.tile([-.026,-.012,0,.012,.026],7),drive)
    return int(ok.sum())


def predecessors(state,goal,layout,remaining):
    """Back up from the goal to staging poses, then to the measured pose."""
    center = state[0,:2]
    angle = np.arctan2(*(goal-center)[::-1])
    turn = np.deg2rad(np.array([0.,-25.,25.,-52.,52.,-78.,78.]))
    unit = np.stack((np.cos(angle+turn),np.sin(angle+turn)),1)
    virtual = state.copy()
    possible = []
    for i,direction in enumerate(unit):
        final = goal-direction*(.032 if i<3 else .023)
        virtual[0,:2] = final
        width = lanes(virtual,goal,layout)
        if not width:
            continue
        possible.append((width,final))
        if remaining==3:
            # One earlier handoff, explicitly checking the intervening contact.
            mid = final+.4*(center-final)
            virtual[0,:2] = mid
            count = lanes(virtual,final,layout)
            if count:
                possible.append((min(count,width),mid))
    return [p for _,p in sorted(possible,key=lambda x:-x[0])]


def propose(state,origin,goal,geometry,layout,remaining):
    p = state[0,:2]
    points = predecessors(state,goal,layout,remaining)
    stage = np.empty((0,5))
    if points:
        v = np.asarray(points)-p
        v = np.repeat(v[(np.linalg.norm(v,axis=1)>.007)&(v@(goal-p)>0)],3,axis=0)
        if len(v):
            commands,ok = contact.rays(geometry,p,np.arctan2(v[:,1],v[:,0]),
                         np.tile([0.,.015,-.015],len(v)//3),np.linalg.norm(v,axis=1)+.003)
            stage = commands[ok][:12]
    moves,labels = [],[]
    for j in (1,2):
        q = state[j,:2]
        drift = np.linalg.norm(q-origin[j,:2])
        if drift>.013 or np.linalg.norm(q-goal)>.118:
            continue
        # Spend only part of the remaining displacement allowance on a sidestep.
        a = np.arctan2(*(q-goal)[::-1])+np.deg2rad(np.repeat([0,-34,34,-68,68],3))
        lever = np.tile([0.,-.023,.023],5)
        drive = np.full(len(a),min(.015,.85*(.020-drift)))
        u,ok = contact.rays(focus(geometry,j),q,a,lever,drive)
        u = sample(u[ok],5)
        moves.extend(u)
        labels.extend([j]*len(u))
    return stage,np.asarray(moves).reshape(-1,5),np.array(labels,int)


def charge(row,origin,goal,layout,remaining):
    pose = np.asarray(row['path'][0])
    count = lanes(pose,goal,layout)
    miss = np.linalg.norm(pose[0,:2]-goal)
    end = np.linalg.norm(np.asarray(row['path'][-1][0][:2])-goal)
    drift = np.linalg.norm(pose[1:,:2]-origin[1:,:2],axis=1).max()
    if miss<=.0095:
        return count,-.005
    blocked = .012*(count==0)+.006*max(0.,1.-count/8)
    penalty = blocked*(1. if remaining==2 else .67)
    if end<=.009 and row['predicted_hit_mass']>=.5:
        penalty *= .20
    if row['body']:
        # Clear first only when an approach remains and forward verification
        # indicates that the extra motion can be used.
        useful = len(row['path'])>1 and end<miss-.008 and count>=3
        penalty += (-.008 if remaining==3 else -.004) if useful else .005
    penalty += .5*max(0.,drift-.015)
    return count,float(np.clip(penalty,-.025,.025))
