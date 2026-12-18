"""Reconstruct the validation loss and per-stream RMS scales using portable inference."""
import numpy as np
from scipy.spatial.transform import Rotation
from pose_lab.representation import matrices, ORIGIN
from object_lab.model import identify, FREE, TOOL, CENTER, WIDTH
from unified_lab.shapes import offsets, catalog
from .model import tiles, components, load
from .contact import solve


def validation(src,base,w,physics=True):
    result = dict(gain=[])
    lookup = tiles([offsets(c) for c in catalog()])
    for hand,path in enumerate((src/'c19val.npz',base/'training/armval.npz')):
        d = load(path)
        x = d['x']
        z = identify(d['p'],w,x.shape[2])
        scale = TOOL if hand else FREE
        delta,log,_,k = components(x[:,0],d['g'],d['a'],z,d['u'],w,hand)
        primary = delta[:,:,0]*scale
        p = x[:,:1,:,:3]*FREE[:3]+ORIGIN+primary[...,:3]
        r = matrices(x[...,3:9].astype(float))
        rot = Rotation.from_rotvec(primary[...,3:].reshape(-1,3)).as_matrix().reshape(*p.shape[:-1],3,3)
        rot = rot@r[:,:1]
        if physics:
            mass = CENTER[0]+WIDTH[0]*z[:,None,:,0].clip(-1,1)
            p = solve(p,rot,lookup[d['ids']][:,None],mass,np.ones_like(mass),k,arena=not hand)
        err = p-(x[:,1:,:,:3]*FREE[:3]+ORIGIN)
        sigma = np.exp(log)*scale[0]
        if hand:
            err,sigma = err[:,-1,0],sigma[:,-1,0]
            result['target_mm'] = float(np.linalg.norm(err,axis=-1).mean()*1000)
        else:
            diff = Rotation.from_matrix((rot@r[:,1:].swapaxes(-1,-2)).reshape(-1,3,3))
            result['deg'] = float(np.rad2deg(diff.magnitude()).mean())
            result['xyz_mm'] = float(np.linalg.norm(err,axis=-1).mean()*1000)
        result['gain'].append(float(np.sqrt((err[...,:2]**2).sum(-1).mean()/(sigma**2).mean())))
    result['score'] = result['xyz_mm']+.8*result['deg']+4*result['target_mm']
    return result
