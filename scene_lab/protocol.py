"""Predefined scene splits and geometry-independent acquisition settings."""
import numpy as np

PITCH = .008
SHAPE = (270, 180, 70)
ORIGIN = (-1.08, -.72, 0.)
WIDTH, HEIGHT, FOCAL = 512, 320, 500.
KINDS = ("drawer", "door", "container", "tool")
VARIANTS = ("reference", "reconstructed", "fault")
HZ, STEPS = 120, 360
SEEDS = dict(dev=260901, test=261203)
COUNTS = dict(dev=4, test=12)
RANGES = [
    ((.405, .515), (.255, .305), (.205, .255)),
    ((.405, .515), (.175, .225), (.405, .495)),
    ((.325, .415), (.225, .265), (.145, .205)),
    ((.365, .455), (.165, .215), (.055, .075)),
]
NOVEL = {"dev": ("stair", "post"), "test": ("arch", "spool", "fork", "cross", "well", "elbow")}


def names(split):
    return [f"{split}_{i:02}" for i in range(COUNTS[split])]


def layout(split, index):
    if index not in range(COUNTS[split]):
        raise ValueError("Bad scene index")
    rng = np.random.default_rng(SEEDS[split]+index)
    slots = [(x, y) for y in [-.33, .33] for x in [-.69, 0., .69]]
    extras = NOVEL[split]
    roles = [*KINDS, extras[2*index % len(extras)], extras[(2*index+1) % len(extras)]]
    objects = []
    for i, j in enumerate(rng.permutation(6)):
        limits = RANGES[i] if i < 4 else ((.25, .39), (.17, .24), (.15, .36))
        size = [float(rng.uniform(a, b)) for a, b in limits]
        center = (np.array(slots[j])+rng.uniform(-.032, .032, 2)).tolist()
        yaw = float(rng.uniform(-np.pi, np.pi))
        objects.append(dict(kind=roles[i], size=size, xy=center, yaw=yaw))
    return objects


def views():
    """First oblique view for the baseline, six additional fits, two unseen views."""
    result = []
    for azimuth, elevation in [(-80, 31), (0, 90), (-20, 24), (40, 36), (100, 26),
                                (160, 34), (220, 25), (-50, 43), (127, 21)]:
        a, e = np.deg2rad([azimuth, elevation])
        eye = np.array([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)])*3.14
        target = (0., 0., .16)
        result.append(((eye+target).tolist(), target, (0, 1, 0) if elevation==90 else (0, 0, 1)))
    return result
