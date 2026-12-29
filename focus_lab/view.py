"""Active second camera, repeated post-probe exposures and deterministic sensor replay."""
import numpy as np
from scipy.spatial.transform import Rotation

from visual_lab.vision import _colours
from unified_lab.vision import estimate

W, H = 512, 320
EYE = np.array([1.17, -.12, .575])
K2 = np.array([[464., 0., (W-1)/2], [0., 464., (H-1)/2], [0., 0., 1.]])
T2 = np.eye(4)
forward = np.array([.545, .0, .116])-EYE
forward /= np.linalg.norm(forward)
right = np.cross(forward, [0., 0., 1.])
right /= np.linalg.norm(right)
T2[:3, :3] = np.stack((right, np.cross(forward, right), forward), axis=1)
T2[:3, 3] = EYE


def install(bench):
    """Register an independently calibrated RGB-D sensor in Kit."""
    import omni.usd
    from isaacsim.sensors.experimental.rtx import CameraSensor
    from pxr import Gf, UsdGeom
    cam = UsdGeom.Camera.Define(omni.usd.get_context().get_stage(), '/World/Focus')
    cam.CreateHorizontalApertureAttr(20.)
    cam.CreateVerticalApertureAttr(20.*H/W)
    cam.CreateFocalLengthAttr(20.*K2[0, 0]/W)
    cam.CreateClippingRangeAttr((.01, 5.))
    cam.AddTranslateOp().Set(Gf.Vec3d(*EYE))
    # USD optical axes are right, up and back.
    q = Rotation.from_matrix(T2[:3,:3]@np.diag([1.,-1.,-1.])).as_quat()
    cam.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(q[3]), Gf.Vec3d(*q[:3])))
    bench.focus = CameraSensor('/World/Focus', resolution=(H,W),
                               annotators=['rgb','distance_to_image_plane'])
    for _ in range(16):
        bench.world.render()


def side(bench):
    # Consume a second view at the same simulation tick. No advance of the physics world.
    rgb = bench.focus.get_data('rgb')[0].numpy()[:, :, :3].copy()
    depth = bench.focus.get_data('distance_to_image_plane')[0].numpy().reshape(H,W).astype(np.float32)
    return rgb,depth


def foreground(rgb, depth):
    """Discard only pixels outside all three accepted paint classes for archival storage."""
    ids = _colours(rgb.reshape(-1,3)).reshape(depth.shape)
    invalid = (ids == 0) | (ids > 3)
    color, z = rgb.copy(), depth.copy()
    color[invalid] = 0
    z[invalid] = 0.
    return color,z


def valid(p):
    return np.isfinite(p).all(axis=-1)


def consensus(poses):
    """Robust SE(2) update at rest. Do not combine incompatible angle branches."""
    poses = np.asarray(poses)
    if poses.shape != (3,3,7):
        raise ValueError('Expected three images of three bodies')
    out = poses[0].copy()
    for i in range(3):
        rows = poses[:,i][valid(poses[:,i])]
        if len(rows)<2:
            continue
        distance = np.linalg.norm(rows[:,None,:2]-rows[None,:,:2],axis=2)
        align = rows[:,3:]@rows[:,3:].T
        agree = (distance<=.0015) & (abs(align)>=np.cos(np.deg2rad(2.5)))
        j = int(np.argmax(agree.sum(1)))
        if agree[j].sum()<2:
            continue
        group = rows[agree[j]]
        q = group[:,3:]*np.sign(align[j,agree[j]])[:,None]
        q = q.mean(0)
        out[i] = np.r_[np.median(group[:,:3],axis=0),q/np.linalg.norm(q)]
    return out


def request(mode, phase, top, tick, previous):
    if mode in ('v128','v46','noview') or valid(top).all():
        return False
    # Check every obscured descent. During a push limit extra requests to 15 Hz.
    return phase=='pre' or previous is None or tick-previous>=16


def fuse(top, other, anchor, phase):
    """Use a complementary view only for missing rows, with a bounded displacement test."""
    out = top.copy()
    distance = np.linalg.norm(other[:,:2]-anchor[:,:2],axis=1)
    limit = np.array([.012]*3 if phase=='pre' else [.17,.055,.055])
    take = ~valid(top) & valid(other) & (distance<limit)
    out[take] = other[take]
    return out


def inputs(z,scan,mode):
    """Replay every acquisition choice from the camera streams alone."""
    poses = np.stack([estimate(c,d,*scan,tabletop=True)
                      for c,d in zip(z['rgb'],z['depth'],strict=True)])
    if len(poses)<2 or len(poses)!=len(z['ticks']):
        raise ValueError('Missing probe')
    burst = [estimate(c,d,*scan,tabletop=True)
             for c,d in zip(z['burst_rgb'],z['burst_depth'],strict=True)]
    if len(burst)!=2:
        raise ValueError('Missing postprobe burst')
    original = poses[1].copy()
    if mode not in ('v128','v46','nosync'):
        poses[1] = consensus([original,*burst])
    delta = np.linalg.norm(poses[1,:,:2]-original[:,:2],axis=1)*1000.
    metrics = dict(probe_mm=[float(a) if np.isfinite(a) else None for a in delta],pre=[],servo=[])
    aux = dict(zip(map(int,z['aux_ticks']),zip(z['aux_rgb'],z['aux_depth'],strict=True),strict=True))
    if len(aux)!=len(z['aux_ticks']) or np.any(np.diff(z['aux_ticks'])<=0):
        raise ValueError('Auxiliary clock is not increasing')
    if not np.array_equal(z['aux_K'],K2) or not np.allclose(z['aux_T'],T2,atol=1.e-12,rtol=0.):
        raise ValueError('Mismatched secondary calibration')
    streams = {}
    for name in ('pre','servo'):
        out = []
        previous = None
        for t,c,d in zip(z[name+'_ticks'],z[name+'_rgb'],z[name+'_depth'],strict=True):
            t = int(t)
            k = int(np.searchsorted(z['ticks'],t,side='right')-1)
            if k<1:
                raise ValueError('Extra frame before probe')
            p = estimate(c,d,*scan,tabletop=True)
            top_visible = valid(p).tolist()
            before = int(valid(p).sum())
            use = request(mode,name,p,t,previous)
            if use:
                if t not in aux:
                    raise ValueError('Missing requested view')
                a,b = aux.pop(t)
                p = fuse(p,estimate(a,b,K2,T2,scan[2],tabletop=True),poses[k],name)
                previous = t
            n = int(valid(p).sum())
            metrics[name].append(dict(tick=t,primary=before,valid=n,requested=use,gained=n-before,top_visible=top_visible))
            out.append(p)
        streams[name] = np.asarray(out).reshape(-1,3,7)
    if aux:
        raise ValueError('Unexpected extra images')
    return poses,streams['pre'],streams['servo'],metrics
