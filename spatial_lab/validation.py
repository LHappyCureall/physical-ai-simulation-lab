"""Score the selected model with the deployed NumPy impulse solver."""
import numpy as np
from scipy.spatial.transform import Rotation
from pose_lab.representation import matrices, ORIGIN
from pose_lab.score import distance
from unified_lab.shapes import catalog, offsets
from object_lab.model import identify
from .model import decode, load, FREE


def restore(x):
    rot = matrices(x[...,3:9].astype(float))
    q = Rotation.from_matrix(rot.reshape(-1,3,3)).as_quat().reshape(*x.shape[:-1],4)
    return np.concatenate((x[...,:3]*FREE[:3]+ORIGIN,q,x[...,9:12],12*x[...,12:]),-1)


def validate_model(src,base,w,impulse=True):
    model = dict(w,gain=np.ones(2))
    result = dict(gain=[])
    for hand,path in enumerate((src/'s21val.npz',base/'objects/training/armval.npz')):
        d = load(path)
        if not np.all(d['ids']==d['ids'][:1]):
            raise ValueError('Expected shared validation geometry')
        layout = [offsets(catalog()[i]) for i in d['ids'][0]]
        x = d['x']
        initial = restore(x[:,0])
        truth = restore(x[:,1:])
        z = identify(d['p'],w,len(layout))
        pred,extras = decode(initial,layout,z,x[:,0],d['g'],d['a'],d['u'],model,hand,
                             endpoint=bool(hand),impulse=impulse)
        sigma = extras['rms']
        if hand:
            pred,truth,sigma = pred[:,-1,0],truth[:,-1,0],sigma[:,-1,0]
        mm,angle = distance(pred,truth)
        result['target_mm' if hand else 'xyz_mm'] = float(mm.mean())
        result['target_deg' if hand else 'deg'] = float(angle.mean())
        result['gain'].append(float(np.sqrt(np.mean(np.sum((pred[...,:2]-truth[...,:2])**2,-1))/
                                            np.mean(sigma**2))))
    result['score'] = result['xyz_mm']+1.5*result['deg']+3*result['target_mm']+1.5*result['target_deg']
    return result
