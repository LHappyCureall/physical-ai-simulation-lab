"""Post-hoc geometric goal-space probes. No planner receives these candidates."""
from itertools import product
import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.audit import read
from unified_lab.arm_score import _scan
from .guard import _clearance


def candidates(state,goal):
    """A finite planar stencil, just inside the 10 mm goal circle."""
    azimuth = np.arange(12)*np.pi/6.
    ring = np.stack((np.cos(azimuth),np.sin(azimuth)),1)
    centers = goal+np.concatenate((np.zeros((1,2)),.005*ring,.00999*ring))
    yaw = np.arange(-180,180,2)
    trial = np.tile(state[None],(len(yaw)*len(centers),1,1))
    trial[:,0,:2] = np.repeat(centers,len(yaw),axis=0)
    trial[:,0,3:] = Rotation.from_euler('z',np.tile(yaw,len(centers)),degrees=True).as_quat()
    return trial,len(yaw)


def probe(state,goal,layout):
    trial,count = candidates(state,goal)
    # Positive means a separating axis for every tile pair. Include a
    # small numerical margin and keep both neighbors fixed throughout.
    endpoint = _clearance(state,trial,layout,endpoint_only=True).min(1)
    valid = np.flatnonzero(endpoint>1.e-6)
    sweep = np.zeros(len(trial),bool)
    for batch in range(0,len(valid),256):
        idx = valid[batch:batch+256]
        sweep[idx] = _clearance(state,trial[idx],layout).min(1)>1.e-6
    # A second endpoint-only diagnostic repositions the closest neighbor
    # radially away from the goal within the stated displacement budget.
    direction = state[1,:2]-goal
    shifted = {}
    for mm in (10,19.99):
        moved = state.copy()
        moved[1,:2] += direction/np.linalg.norm(direction)*(mm/1000.)
        pair = _clearance(moved[1:],moved[None,1:],layout[1:],endpoint_only=True)
        if pair.min()<=1.e-6:
            raise ValueError('Repositioned neighbor overlaps the far piece')
        free = _clearance(moved,trial,layout,endpoint_only=True).min(1)>1.e-6
        shifted[str(mm)] = int(free.sum())
    return dict(exact=int(np.sum(valid<count)),near=len(valid),line=int(sweep.sum()),shifted=shifted,
                max_gap_mm=float(1000*endpoint.max()),center_gap_mm=float(1000*endpoint[:count].max()))


def diagnose(root):
    result = dict(center_candidates=180,all_candidates=4500,neighbor_motion_mm=0,
                  tolerance_mm=10.,yaw_spacing_deg=2,sweep_samples=9)
    for cohort in ('robot','guard'):
        rows = []
        for split,i in product(('low','high'),range(6)):
            src = root/cohort/split
            _,_,layout = _scan(src/'scan.npz',read(src/'manifest.json')['scan_sha256'])
            with np.load(src/f'risk-{i:03d}.npz') as z:
                stats = probe(z['observed'][0],z['goal'],layout)
                rows.append(dict(split=split,index=i,**stats))
        result[cohort] = {key:sum(r[key]>0 for r in rows) for key in ('exact','near','line')}
        result[cohort]['shifted'] = {key:sum(r['shifted'][key]>0 for r in rows) for key in ('10','19.99')}
        result[cohort]['cases'] = rows
    return result
