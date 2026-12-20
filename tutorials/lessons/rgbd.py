"""Reconstruct a scene from RGB-D"""
import itertools
import math

# World units are centimetres. Coordinates identify voxel centers.
SIDE = 13
CENTER = SIDE//2
FOCAL = 90.
PRINCIPAL = 32.
GRID = list(itertools.product(range(SIDE), repeat=3))
CAMERAS = ((0, -1), (0, 1), (1, -1), (1, 1), (2, 1))


def shape():
    """A hollow bin with one solid bottom layer."""
    return {(x, y, z) for x, y, z in GRID if 2 <= x <= 10 and 2 <= y <= 10 and
            z <= 7 and (z == 0 or x in (2, 10) or y in (2, 10))}


def pixel(point, camera):
    axis, sign = camera
    # Aim along a world axis, with a right-handed camera basis.
    u = point[(axis+1) % 3]-CENTER
    v = -sign*(point[(axis+2) % 3]-CENTER)
    z = 30.-sign*(point[axis]-CENTER)
    return (math.floor(PRINCIPAL+FOCAL*u/z), math.floor(PRINCIPAL+FOCAL*v/z)), z


def unproject(u, v, z, focal, cx, cy):
    return (u-cx)*z/focal, (v-cy)*z/focal, z


def render(solid, camera):
    """Splat voxel centers to a depth buffer. Missing pixels mark free rays."""
    frame = {}
    for p in solid:
        uv, z = pixel(p, camera)
        if uv not in frame or frame[uv][3] > z:
            frame[uv] = (53, 144, 120, z)
    return frame


def carve(frames):
    def occupied(point):
        for camera, frame in frames:
            uv, z = pixel(point, camera)
            if uv not in frame or z < frame[uv][3]:
                return False
        return True
    return {p for p in GRID if occupied(p)}


def drop(solid):
    """Axial point probe. Report free descent from rim to first support in cm."""
    hits = [z for x, y, z in solid if x == y == CENTER]
    return None if not hits else 7-max(hits)


def configure(parser):
    parser.add_argument("--views", type=int, choices=range(1, 6), default=5)


def run(args):
    truth = shape()
    for count in sorted({1, args.views}):
        estimate = carve([(cam, render(truth, cam)) for cam in CAMERAS[:count]])
        if not truth <= estimate:
            raise ValueError("Free-space carving removed a measured solid")
        iou = len(estimate & truth)/len(estimate | truth)
        depth = drop(estimate)
        passed = depth is not None and depth >= 6
        print(f"{count} view(s)   IoU {iou:.3f}   descent {depth} cm   usable {passed}")
