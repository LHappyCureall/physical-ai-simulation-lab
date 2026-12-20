"""Disjoint footprint and latent-property trials for object-level dynamics."""
import numpy as np
from pose_lab.planner import cases
from pose_lab.protocol import path, commands_for, yaw_quat, Z
from unified_lab.shapes import catalog, offsets

DEV = (11, 3, 39, 32, 5)
TEST = (9, 4, 36, 13, 2, 54, 10, 41)
POOL = tuple(sorted(set(range(71))-set(DEV+TEST)))
# Worlds, objects, seconds, seed. The arm data use the same three-object predictor.
SPLITS = {
    'train2':(672,2,12,17102), 'train3':(672,3,12,17103), 'train4':(672,4,12,17104),
    'val3':(96,3,12,17203), 'val5':(8,5,12,17205),
    'test3':(96,3,12,17303), 'test5':(96,5,12,17305), 'long8':(16,8,24,17308),
    'armtrain':(9216,3,1,18101), 'armval':(288,3,1,18201), 'armtest':(288,3,1,18301),
    # V19 continuation. Disjoint seeds, same held-out shape families as V17.
    'c19train':(384,4,24,19104), 'c19val':(48,4,24,19204),
    'c19five':(72,5,12,19305), 'c19eight':(24,8,36,19308),
    'arm20test':(384,3,1,20301),
    'c19check':(32,6,18,19406),  # separate held-out check for the geometric repair
    # Spatial impulse continuation. New seeds retain the original held-out shapes.
    's21train':(384,4,36,21104), 's21val':(48,4,36,21204),
    's21five':(64,5,18,21305), 's21eight':(20,8,48,21308),
    'arm22test':(384,3,1,22301),
    # V23 recursive state integration. Reuse held-out shapes, change every scene seed.
    'r23train':(240,4,48,23104), 'r23val':(24,4,48,23204),
    'r23five':(48,5,18,23305), 'r23eight':(16,8,60,23308),
    'arm24test':(288,3,1,24301),
    'r24check':(16,6,48,24406),  # independent post-training support stabilization check
    'r24blend':(20,8,60,24508),  # fresh confirmation for validation-calibrated readout
    # Implicit integration and uncertainty calibration on fresh worlds.
    'i25train':(192,4,60,25104), 'i25val':(24,4,60,25204),
    'i25cal':(20,6,60,25206), 'i25five':(48,5,18,25305),
    'i25eight':(16,8,72,25308),
    # V27. New rollouts, same held-out shape families.
    'i27train':(192,4,72,27104), 'i27val':(24,4,72,27204),
    'i27five':(48,5,24,27305), 'i27eight':(16,8,84,27308),
    'arm28test':(96,3,1,28303),
    # V27 follow-up, frozen equal and 24-second decaying two-model readouts.
    'i27confirm':(16,8,84,27408),
    # V29 and V30 share training with V27, but use new test trajectories.
    'a29five':(48,5,24,29305), 'a29eight':(16,8,84,29308),
    'arm30test':(96,3,1,30303),
    # Replication after evaluating a29eight. Same frozen checkpoints and fusion.
    'a29confirm':(16,8,84,29408),
    's31five':(48,5,24,31305), 's31eight':(16,8,84,31308),
    'arm32test':(192,3,1,32303),
    's31confirm':(16,8,84,31408),
    'f33five':(48,5,24,33305), 'f33eight':(16,8,84,33308),
    'arm34test':(192,3,1,34303), 'f33confirm':(16,8,84,33408),
    # V38 post-training replication with locked readouts and unseen forces.
    's38blind':(8,8,84,38408),
    # V40 locked eight-body collision and force sequence replication.
    'h40blind':(8,8,84,40408),
    # V42 hard-replay study, independent forces and initial states.
    'r42blind':(8,8,84,42408),
    # V46 independent long-horizon test with the same held-out family.
    'p46blind':(8,8,84,46408),
    # V48 predeclared angular momentum transfer experiment.
    'r48blind':(8,8,84,48408),
    'c50blind':(8,8,84,50408),  # V50 event-conditioned 84 s rotation test.
    'c50confirm':(8,8,84,50508),  # V50 frozen onset classifier confirmation.
}


def arm_layout(split):
    ids = DEV if split=='dev' else TEST
    return tuple(offsets(catalog()[i]) for i in ids[:3])


def robot(split):
    rng = np.random.default_rng(18151 if split=='dev' else 18152)
    layouts = cases(split)
    masses = rng.permutation(np.linspace(.124,.326,len(layouts)))
    mu = .172 if split=='dev' else .427
    return [(s,g,np.array([[mass,mu],[.221,.241],[.256,.369]]))
            for (s,g),mass in zip(layouts,masses)]


def command(rng,s,probe=False):
    w = len(s)
    end = rng.uniform(-.026,.021 if probe else .051,w)
    offset = rng.uniform(-.019,.019,w)
    side = rng.uniform(-.014 if probe else -.030,.014 if probe else .030,w)
    return commands_for(s[:,0],end,offset,side,rng.choice([.34,.40,.46],w)).astype('f')


def make(key):
    w,n,seconds,seed = SPLITS[key]
    rng = np.random.default_rng(seed)
    t = 120*seconds
    if 'train' in key:
        ids = np.stack([rng.choice(POOL,n,replace=False) for _ in range(w)])
    else:
        ids = np.tile((DEV if 'val' in key else TEST)[:n],(w,1))
    props = rng.uniform([.12,.08],[.33,.56],(w,n,2))
    # Interleave disjoint friction grids. Mass is sampled independently of shape and command.
    props[...,1] = np.floor(props[...,1]*100)*.01 + (.0 if 'train' in key else .003 if 'val' in key else .007)
    s = np.zeros((w,n,13),'f')
    s[...,2] = Z+.0001
    s[...,3:7] = yaw_quat(rng.uniform(-np.pi,np.pi,(w,n)))
    f = np.zeros((w,t,n,3),'f')
    pf = np.zeros((w,120,n,3),'f')
    cmd = np.zeros((w,5),'f')
    pc = cmd.copy()
    if key.startswith('arm'):
        s[:,1,0] = rng.uniform(.132,.207,w)
        s[:,1,1] = rng.uniform(-.092,.092,w)
        s[:,2,0] = rng.uniform(.135,.214,w)
        s[:,2,1] = np.where(s[:,1,1]>0,-1.,1.)*rng.uniform(.138,.165,w)
        pre = s.copy()
        pre[:,1:,0] += .105
        pre[...,3:7] = yaw_quat(rng.uniform(-np.pi,np.pi,(w,n)))
        cmd = command(rng,s)
        pc = command(rng,pre,True)
        clock = np.arange(121)[None]/120.
        paddle = path(cmd[:,None],clock).astype('f')
        pp = path(pc[:,None],clock).astype('f')
    else:
        # Probe each body on the same surface in a separated lane, before resetting poses.
        pre = s.copy()
        pre[...,0] = np.where(np.arange(n)<4,-.265,.03)
        pre[...,1] = (np.arange(n)%4-1.5)*.165
        pf[:,:5,:,0] = rng.uniform(.055,.079,(w,1,n))*24
        theta = rng.uniform(-np.pi,np.pi,(w,1))+np.arange(n)[None]*2*np.pi/n
        u = np.stack((np.cos(theta),np.sin(theta)),-1)
        s[...,:2] = u*rng.uniform(.131 if n<5 else .205,.178 if n<5 else .228,(w,n,1))
        s[...,2] = rng.uniform(.20,.25,(w,n))
        q = rng.normal(size=(w,n,4))
        s[...,3:7] = q/np.linalg.norm(q,axis=-1,keepdims=True)
        s[...,7:9] = -u*rng.uniform(.77,1.25,(w,n,1))
        s[...,9] = rng.uniform(-.17,.21,(w,n))
        s[...,10:] = rng.uniform(-9,9,(w,n,3))
        # Impulses are prescribed independently of mass so the network cannot read mass from inputs.
        for k in range(96,t-48,108):
            angle = rng.uniform(-np.pi,np.pi,w)
            strength = rng.uniform(.09,.18,w)
            idx = rng.integers(n,size=w)
            for j in range(2):
                impulse = np.column_stack((np.cos(angle)*strength*(-1)**j,
                                           np.sin(angle)*strength*(-1)**j,rng.uniform(.145,.295,w)))
                f[np.arange(w),k:k+6,(idx+j)%n] = impulse[:,None]*20
        paddle = np.broadcast_to(np.array([.65,0,.5],'f'),(w,t+1,3)).copy()
        pp = paddle[:,:121].copy()
    return dict(state0=s,paddle=paddle,force=f,ids=ids.astype(np.int32),props=props.astype('f'),
                probe0=pre,probe_force=pf,probe_paddle=pp,cmd=cmd,probe_cmd=pc)
