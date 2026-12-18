"""Recover shapes from an isolated scan and twists from causal RGB-D bursts."""
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation

from .vision import scan, estimate
from pose_lab.geometry import HZ


def twist(triplet):
    """Use the longer difference when available. Reject inconsistent pose jumps."""
    if not np.isfinite(triplet[-2:]).all():
        return None
    out = []
    for a,b,c in triplet.transpose(1,0,2):
        span = 3 if np.isfinite(a).all() else 1
        left = a if span==3 else b
        r = Rotation.from_quat(c[3:])
        w = (r*Rotation.from_quat(left[3:]).inv()).as_rotvec()*HZ/span
        v = (c[:3]-left[:3])*HZ/span
        last = (r*Rotation.from_quat(b[3:]).inv()).magnitude()*HZ
        if np.linalg.norm(w)>75 or last>85 or np.linalg.norm(v)>3.5:
            return None
        out.append(np.r_[c,v,w])
    return np.stack(out)


def burst_states(raw):
    n,t = raw.shape[:2]
    out = np.full((n,t//3,3,13),np.nan)
    for i in range(n):
        for j, burst in enumerate(raw[i].reshape(-1,3,3,7)):
            state = twist(burst)
            if state is not None:
                out[i,j] = state
    return out


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def observe(source, source_sha, ticks):
    with np.load(source) as archive:
        z = dict(archive)
    if str(z['source_sha256'])!=source_sha or int(z['burst_hz'])!=5 or int(z['hz'])!=HZ:
        raise ValueError('Mismatched camera provenance')
    scheduled = (np.arange(HZ//5,ticks,HZ//5)[:,None]-[3,1,0]).ravel()
    np.testing.assert_array_equal(z['ticks'],scheduled)
    ptr = z['ptr']
    n = len(z['center'])
    if (n!=8 or len(ptr)!=len(scheduled)*n+1 or ptr[0]!=0 or (np.diff(ptr)<=0).any()
            or any(len(z[k])!=ptr[-1] for k in ('pixel','distance','color'))):
        raise ValueError('Invalid sparse pixel offsets')
    T = np.tile(z['T'],(n,1,1))
    T[:,:2,3] -= z['center']
    layout = scan(z['scan_rgb'],z['scan_depth'],z['K_tiles'][0],T[0])
    rgb = np.zeros_like(z['scan_rgb'])
    depth = np.zeros_like(z['scan_depth'])
    poses = np.empty((n,len(scheduled),3,7))
    for k in range(len(scheduled)):
        for i in range(n):
            p = k*n+i
            seg = slice(ptr[p],ptr[p+1])
            ids = z['pixel'][seg]
            rgb.fill(0)
            depth.fill(0)
            rgb.reshape(-1,3)[ids] = z['color'][seg]
            depth.ravel()[ids] = z['distance'][seg]
            poses[i,k] = estimate(rgb,depth,z['K_tiles'][i],T[i],layout)
        if k%60==59:
            print(source.name, k+1, '/', len(scheduled), flush=True)
    return layout,scheduled,poses,burst_states(poses)
