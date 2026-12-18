"""Supplemental short-horizon rotation prior, fixed before the spincheck recording."""
import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.geometry import CELL, FLOOR, HEIGHT
from pose_lab.push import orient


def stabilize(s, predicted, layout):
    """Use current angular velocity for up to 200 ms, stopping near support contact.

    The estimated time to the current support height assumes ballistic motion,
    constant support geometry and no future impacts. This is an approximation.
    Longer gaps keep the recurrent model's own orientation prediction.
    """
    r = orient(s)
    low = np.stack([(r[:,i,2,:2]@tile.T).min(-1) for i,tile in enumerate(layout)],1)
    support = abs(r[:,:,2])@np.array([CELL,CELL,HEIGHT])*.5
    clearance = np.maximum(0.,s[:,:,2]-FLOOR+low-support)
    vz = s[:,:,9]
    time = (vz+np.sqrt(vz**2+2*9.81*clearance))/9.81
    spin = s[:,:,10:13]
    speed = np.linalg.norm(spin,axis=-1)
    # Damp rotation if contact is imminent. Static estimates stay fixed.
    span = np.where(speed < .35,0.,np.where(clearance>.002,time+.015,.035))
    result = predicted.copy()
    for j in range(min(2,predicted.shape[1])):
        dt = np.minimum(.1*(j+1),span)
        change = Rotation.from_rotvec((spin*dt[...,None]).reshape(-1,3))
        base = Rotation.from_quat(s[:,:,3:7].reshape(-1,4))
        result[:,j,:,3:] = (change*base).as_quat().reshape(len(s),3,4)
    return result
