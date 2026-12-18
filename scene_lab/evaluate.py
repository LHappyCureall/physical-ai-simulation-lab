"""V9. Fit only the input views, then score against held cameras and analytic solids."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from scipy.ndimage import binary_erosion, find_objects, label
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, cKDTree

from .fusion import carve
from .protocol import HEIGHT, WIDTH, KINDS, PITCH, SHAPE, ORIGIN, names, layout, views
from .render_score import held_iou


def frames(path, count):
    with np.load(path, allow_pickle=False) as a:
        rgb, d, K, T = (a[k] for k in ("rgb", "depth", "K", "T"))
    if (rgb.shape != (count, HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8 or
            d.shape != rgb.shape[:3] or d.dtype != np.uint16 or T.shape != (count, 4, 4)):
        raise ValueError("Bad RGB-D bundle")
    depth = d.astype(np.float32)/10000.
    depth[d == 65535] = np.inf
    return [dict(rgb=rgb[j], depth=depth[j], K=K, T=T[j]) for j in range(count)]


def objects(grid):
    """Unsupervised components and tight in-plane rectangles. No object count supplied."""
    comp, _ = label(grid, structure=np.ones((3, 3, 3)))
    found = []
    for i, box in enumerate(find_objects(comp), 1):
        block = comp[box] == i
        if block.sum() < 80:
            continue
        xy = np.argwhere(block.any(axis=2))
        if len(xy) < 3 or np.linalg.matrix_rank(xy-xy[0]) < 2:
            continue
        hull = xy[ConvexHull(xy).vertices]
        edges = np.diff(np.vstack((hull, hull[:1])), axis=0)
        angles = np.unique(np.arctan2(edges[:, 1], edges[:, 0]) % (np.pi/2))
        axes = np.stack((np.cos(angles), np.sin(angles)), axis=1)
        orient = np.stack((axes, axes[:, ::-1]*[-1, 1]), axis=1)
        # Box dimensions represent full cells, not just their centres.
        projections = np.einsum("ij,kdj->ikd", hull, orient)
        span = np.ptp(projections, axis=0)+np.abs(orient).sum(axis=2)
        j = np.argmin(span.prod(axis=1))
        center = ((projections[:, j].min(0)+projections[:, j].max(0))*.5) @ orient[j]
        xy0 = np.asarray(ORIGIN[:2])+PITCH*(center+.5+[s.start for s in box[:2]])
        raw = PITCH*np.array([*sorted(span[j], reverse=True), block.shape[2]])
        # Fixed outer-cell allowance estimated on the four development scenes.
        # Only the derived fixture dimensions change, never the scored occupancy.
        size = np.maximum(PITCH, raw - PITCH*np.array([1.5, 1.5, .25]))
        yaw = angles[j]+(np.pi/2 if span[j, 1] > span[j, 0] else 0)
        found.append(dict(xy=xy0.tolist(), size=size.tolist(), raw_size=raw.tolist(), yaw=float(yaw),
                          voxels=int(block.sum())))
    return found


def predict(input_file):
    fit = frames(input_file, 7)
    one = carve(fit[:1], ORIGIN, SHAPE, PITCH)
    multi = carve(fit, ORIGIN, SHAPE, PITCH)
    return one, multi, objects(multi)


def voxelize(specs):
    """Rasterize the exact union of the primitive solids at cell centres."""
    x, y, z = [a+PITCH*(np.arange(n)+.5) for a, n in zip(ORIGIN, SHAPE)]
    oracle = np.zeros(SHAPE, np.uint8)
    for i, obj in enumerate(specs, 1):
        c, s = np.cos(obj["yaw"]), np.sin(obj["yaw"])
        dx, dy = x[:, None]-obj["xy"][0], y[None, :]-obj["xy"][1]
        u, v = c*dx+s*dy, c*dy-s*dx
        for part in obj["parts"]:
            cx, cy, cz = part["center"]
            a, b, h = u-cx, v-cy, z-cz
            axis = part["axis"]
            if axis is None:
                w, d, height = part["size"]
                footprint = (abs(a)<=w/2) & (abs(b)<=d/2)
                ii, jj = np.where(footprint)
                oracle[ii[:, None], jj[:, None], np.where(abs(h)<=height/2)[0]] = i
            else:
                r, length = part["size"]
                if axis == "Z":
                    mask = a*a+b*b<=r*r
                    ii, jj = np.where(mask)
                    oracle[ii[:, None], jj[:, None], np.where(abs(h)<=length/2)[0]] = i
                else:
                    shaft, radial = (a, b) if axis == "X" else (b, a)
                    ii, jj = np.where((abs(shaft)<=length/2) & (abs(radial)<=r))
                    m, k = np.where(radial[ii, jj, None]**2 + h*h <= r*r)
                    oracle[ii[m], jj[m], k] = i
    if not set(np.unique(oracle)) == set(range(len(specs)+1)):
        raise ValueError("Missing reference geometry")
    return oracle


def match(specs, predicted):
    """Assign by planar proximity after fitting. Missing instances stay missing."""
    if not predicted:
        return [None]*len(specs)
    a, b = [np.array([o["xy"] for o in seq]) for seq in (specs, predicted)]
    dist = np.linalg.norm(a[:, None]-b, axis=-1)
    rows, cols = linear_sum_assignment(dist)
    result = [None]*len(specs)
    for i, j in zip(rows, cols):
        if dist[i, j] <= .12:
            result[i] = int(j)
    return result


def measure(grid, oracle, held, specs):
    truth = oracle > 0
    inter = (grid & truth).sum()
    # Assign every voxel, including false positives, to a planar region for
    # measuring extra-shape IoU. Regions are used only for scoring.
    x, y = [a+PITCH*(np.arange(n)+.5) for a, n in zip(ORIGIN[:2], SHAPE[:2])]
    owner = np.argmin([(x[:, None]-o["xy"][0])**2+(y[None, :]-o["xy"][1])**2
                       for o in specs], axis=0)
    extra = owner >= len(KINDS)
    extra_iou = (grid & truth)[extra].sum()/(grid | truth)[extra].sum()
    outer, target = [np.argwhere(g & ~binary_erosion(g)) for g in (grid, truth)]
    if len(outer):
        precision, recall = [float((cKDTree(b).query(a)[0] <= 2.).mean())
                             for a, b in [(outer, target), (target, outer)]]
    else:
        precision = recall = 0.
    return dict(volume_iou=float(inter/(grid | truth).sum()),
                surface_f1=float(2*precision*recall/max(precision+recall, 1e-10)),
                extra_iou=float(extra_iou),
                held_iou=held_iou(grid, held, ORIGIN, PITCH))


def verify_cameras(bundle):
    for f, (eye, target, _) in zip(bundle, views(), strict=True):
        np.testing.assert_allclose(f["T"][:3, 3], eye, atol=1e-8)
        direction = np.subtract(target, eye)
        np.testing.assert_allclose(f["T"][:3, 2], direction/np.linalg.norm(direction), atol=1e-8)


def score(folder, split, index, one, multi, predicted):
    specs = json.loads((folder/"oracle.json").read_text(encoding="utf8"))
    if [{k: v for k, v in o.items() if k != "parts"} for o in specs] != layout(split, index):
        raise ValueError("Incorrect layout or seed")
    held = frames(folder/"held.npz", 2)
    verify_cameras(frames(folder/"input.npz", 7)+held)
    ref = voxelize(specs)
    mapping = match(specs, predicted)
    errors = [1000*np.linalg.norm(np.subtract(o["xy"], predicted[j]["xy"]))
              for o, j in zip(specs, mapping) if j is not None]
    result = dict(one=measure(one, ref, held, specs), multi=measure(multi, ref, held, specs),
                  candidates=len(predicted), matched=len(errors),
                  center_mm=float(np.mean(errors)) if errors else None, assignment=mapping)
    return result, ref > 0


def summarize(reports):
    summary = {key: {k: float(np.mean([r[key][k] for r in reports])) for k in reports[0][key]}
               for key in ("one", "multi")}
    summary.update(scenes=len(reports), objects=6*len(reports),
                   matches=sum(r["matched"] for r in reports),
                   candidates=sum(r["candidates"] for r in reports))
    rng = np.random.default_rng(5902)
    diff = np.array([r["multi"]["volume_iou"]-r["one"]["volume_iou"] for r in reports])
    ci = np.quantile(rng.choice(diff, (10000, len(diff))).mean(1), [.025, .975])
    summary.update(paired_gain=float(diff.mean()), gain_ci95=ci.tolist(),
                   wins=int((diff>0).sum()))
    return summary


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")


def evaluate(source, dest, split):
    dest.mkdir(parents=True, exist_ok=False)
    reports = []
    for i, name in enumerate(names(split)):
        folder = dest/name
        folder.mkdir()
        for filename in ("input.npz", "held.npz", "oracle.json"):
            shutil.copyfile(source/name/filename, folder/filename)
        one, multi, predicted = predict(folder/"input.npz")
        write(folder/"objects.json", predicted)
        report, truth = score(folder, split, i, one, multi, predicted)
        np.savez_compressed(folder/"volumes.npz", one=np.packbits(one), multi=np.packbits(multi),
                            truth=np.packbits(truth))
        write(folder/"metrics.json", report)
        reports.append(report)
        print(name, report, flush=True)
    summary = summarize(reports)
    print(summary)
    write(dest/"summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("split", choices=["dev", "test"])
    a = p.parse_args()
    evaluate(a.source, a.dest, a.split)
