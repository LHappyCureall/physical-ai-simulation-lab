"""V154. Randomize recorded RGB-D streams and register the perturbed observations."""
from pathlib import Path

import numpy as np

from belief_lab.vision_fit import FAMILIES, examples
from focus_lab.view import fuse
from object_lab.observations import digest
from pose_lab.audit import read
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate

ROOT = Path(__file__).resolve().parents[1]/'reference'
SEED = 154073
SETTINGS = dict(train='repeat',holdout='belief',seed=SEED,
                pixel_sigma_mm=[.04,.23],depth_bias_mm=[-.15,.15],
                rgb_gain=[.78,1.18],rgb_sigma=6.,hole_probability=[0.,.05],
                outlier_probability=.012,outlier_mm=[2.,8.],
                occlusion_probability=.22,occlusion_span_px=[10,32])


class Camera:
    """Persistent gain and range bias per camera, independent corruption each frame."""
    def __init__(self,rng):
        self.rng = rng
        self.gain = rng.uniform(*SETTINGS['rgb_gain'],size=3)
        self.bias = .001*rng.uniform(*SETTINGS['depth_bias_mm'])
        self.sigma = .001*rng.uniform(*SETTINGS['pixel_sigma_mm'])
        self.counts = dict(frames=0,foreground=0,holes=0,outliers=0,occluders=0,occluded=0)

    def jitter(self,rgb,depth):
        rng = self.rng
        c,d = rgb.copy(),depth.copy()
        # Servo records contain accepted paint pixels. Preserve zero background.
        v,u = np.nonzero((depth>0.)&np.isfinite(depth))
        n = len(v)
        self.counts['frames'] += 1
        self.counts['foreground'] += n
        if not n:
            return c,d
        noisy = rgb[v,u]*self.gain+rng.normal(0.,SETTINGS['rgb_sigma'],(n,3))
        c[v,u] = np.clip(np.rint(noisy),0,255).astype(np.uint8)
        depth = depth[v,u].astype(float)+self.bias+rng.normal(0.,self.sigma,n)
        outliers = rng.random(n)<SETTINGS['outlier_probability']
        self.counts['outliers'] += int(outliers.sum())
        depth[outliers] += .001*rng.uniform(*SETTINGS['outlier_mm'],size=outliers.sum())*rng.choice([-1.,1.],outliers.sum())
        holes = rng.random(n)<rng.uniform(*SETTINGS['hole_probability'])
        self.counts['holes'] += int(holes.sum())
        depth[holes] = 0.
        d[v,u] = depth
        if rng.random()<SETTINGS['occlusion_probability']:
            k = rng.integers(n)
            h,w = rng.integers(SETTINGS['occlusion_span_px'][0],SETTINGS['occlusion_span_px'][1]+1,size=2)
            rows = slice(max(0,v[k]-h//2),v[k]+h-h//2)
            cols = slice(max(0,u[k]-w//2),u[k]+w-w//2)
            self.counts['occluders'] += 1
            self.counts['occluded'] += int(np.count_nonzero(d[rows,cols]))
            d[rows,cols] = 0.
            c[rows,cols] = 0
        return c,d

    def pose(self,rgb,depth,*scan):
        return estimate(*self.jitter(rgb,depth),*scan,tabletop=True)


def sequences(z):
    return [row for pre,*row in examples(z) if not pre]


def randomized(z,scan,cameras):
    top,aux = cameras
    primary = zip(z['servo_ticks'],z['servo_rgb'],z['servo_depth'],strict=True)
    secondary = dict(zip(z['aux_ticks'],zip(z['aux_rgb'],z['aux_depth'],strict=True),strict=True))
    out = []
    # The archived exposure schedule is fixed. If the primary degrades we
    # can only fall back to secondary exposures actually recorded at this tick.
    for t,c,d in primary:
        pose = top.pose(c,d,*scan)
        if t in secondary:
            k = np.searchsorted(z['ticks'],t,side='right')-1
            other = aux.pose(*secondary[t],z['aux_K'],z['aux_T'],scan[2])
            pose = fuse(pose,other,z['observed'][k],'servo')
        out.append(pose)
    return sequences(dict(z,servo_pose=np.asarray(out).reshape(-1,3,7)))


def archive(split):
    """Entire trajectories are assigned to a single fold before augmentation."""
    fold = SETTINGS[split]
    if fold not in ('repeat','belief'):
        raise ValueError('Expected train or holdout')
    sources,counts = {},{}
    clean,noisy = [],[]
    def track(path):
        sources[path.relative_to(ROOT).as_posix()] = digest(path)
        return path
    for si,s in enumerate(FAMILIES):
        folder = ROOT/fold/'paired'/s
        meta = read(track(folder/'manifest.json'))
        if (meta['block']!='paired' or meta['split']!=s or meta['hz']!=240 or
                (folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()):
            raise ValueError('Wrong archived recordings')
        scan = _scan(track(folder/'scan.npz'),meta['scan_sha256'])
        for i in range(27):
            rng = np.random.default_rng([SEED,int(split=='holdout'),si,i])
            cameras = [Camera(rng),Camera(rng)]
            with np.load(track(folder/f'full-{i:03d}.npz'),allow_pickle=False) as raw:
                z = {k:raw[k] for k in ('state','phase','ticks','observed','actions','pre_ticks','pre_pose',
                                        'servo_rgb','servo_depth','servo_pose','servo_ticks',
                                        'aux_rgb','aux_depth','aux_ticks','aux_K','aux_T')}
            clean.extend(sequences(z))
            noisy.extend(randomized(z,scan,cameras))
            for camera in cameras:
                for k,v in camera.counts.items():
                    counts[k] = counts.get(k,0)+v
    return clean,noisy,dict(sources=sources,pixels=counts,layouts=27*len(FAMILIES),strokes=len(clean))
