"""Continuous translation of the Panda paddle against RGB-D tile prisms.

The difference of a prism and a swept axis-aligned box is a zonotope with
seven generators. A separating plane is normal to a pair of the generators.
For each straight piece of the tracked descent this tests all such planes,
including the six planes involving the direction of travel. Positive gaps
are lower bounds on Euclidean separation. All calculations are in metres.
"""
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.geometry import CELL, HEIGHT, PADDLE, FLOOR
from . import robot

CHECK = 44
KNOTS = np.array([0,CHECK,53,58,64,72,84,96])
POLE = np.array([0.,0.,FLOOR+HEIGHT/2])
TILE = np.array([CELL,CELL,HEIGHT])/2
HALF = np.asarray(PADDLE)/2
EYE = np.eye(3)


def features(xy):
    """Hinge basis follows the sharp tracking change at the outer workspace."""
    x,y = np.asarray(xy).T
    r = np.hypot(x,y)
    b = np.stack([np.ones(len(x)),x,y,y*y,x*y,(x-.50)**2],1)
    bends = np.maximum(0.,(r[:,None]-np.array([.38,.46,.52,.55,.57,.58,.59,.60,.61,.62,.63]))*100.)
    return np.column_stack((b,bends,bends*y[:,None]))


@lru_cache(maxsize=2)
def load(path=robot.SWEEP):
    with np.load(path,allow_pickle=False) as z:
        if not np.array_equal(z['ticks'],KNOTS):
            raise ValueError('Wrong descent clock')
        w = z['weights']
    if w.shape!=(features(np.zeros((1,2))).shape[1],3*len(KNOTS)) or not np.isfinite(w).all():
        raise ValueError('Malformed paddle response')
    return w


def paths(xy,w,tcp=None):
    traj = (features(xy)@w).reshape(len(xy),len(KNOTS),3)
    traj += np.column_stack((xy,np.zeros(len(xy))))[:,None,:]
    if tcp is not None:
        if len(xy)!=1 or not np.isfinite(tcp).all():
            raise ValueError('A live observation belongs to exactly one approach')
        traj = traj[:,1:].copy()
        # A tracking residual measured before contact decays as the servo settles.
        traj += (np.asarray(tcp)-traj[0,0])*np.exp(-(KNOTS[1:]-CHECK)/20.)[:,None]
    return traj


def gaps(trajectory,state,layout):
    """Minimum signed SAT margins per candidate and object over a 3-D polyline."""
    xyz = np.asarray(trajectory,dtype=float)
    if (xyz.ndim!=3 or xyz.shape[1]<2 or xyz.shape[2]!=3 or not np.isfinite(xyz).all()
            or np.shape(state)!=(3,7) or len(layout)!=3 or not np.isfinite(state).all()):
        raise ValueError('Invalid swept body or pose')
    R = Rotation.from_quat(state[:,3:7]).as_matrix()
    # Rows of B are the local prism axes in world coordinates.
    B = R.transpose(0,2,1)
    directions = (xyz[:,1:]-xyz[:,:-1])*.5
    midpoints = (xyz[:,1:]+xyz[:,:-1])*.5
    fixed = np.concatenate((np.broadcast_to(EYE,B.shape),B),axis=1)
    cross = np.cross(EYE[None,:,None],B[:,None,:,:]).reshape(3,9,3)
    fixed_normals = np.concatenate((fixed,cross),axis=1)
    along = np.cross(fixed[:,None,None],directions[None,:,:,None])
    axes = np.concatenate((np.broadcast_to(fixed_normals[:,None,None],
                          along.shape[:3]+(15,3)),along),axis=-2)
    length = np.sqrt((axes*axes).sum(-1))
    axes /= np.maximum(length[...,None],1.e-14)
    half = np.abs(axes)@HALF + np.abs(np.einsum('bnskd,bjd->bnskj',axes,B))@TILE
    half += np.abs(np.einsum('bnskd,nsd->bnsk',axes,directions))
    # Skip parallel edges. A zero-length piece still has the 15 static axes.
    half[length<1.e-12] = np.inf
    out = []
    for j,cells in enumerate(layout):
        centers = np.asarray(cells)@B[j,:2]+state[j,:3]
        separation = midpoints[:,:,None,:]-centers
        distances = np.abs(separation@axes[j].swapaxes(-1,-2))-half[j][:,:,None]
        out.append(distances.max(-1).min((1,2)))
    return np.stack(out,1)


def assess(xy,w,state,layout,tcp=None):
    return 1000.*gaps(paths(np.asarray(xy),w,tcp),state,layout)
