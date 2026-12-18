"""Greedy, outward-oriented meshing of occupied XYZ cells, including cavities."""

import argparse
from pathlib import Path

import numpy as np


def _rectangles(faces):
    """Consume same-sign runs, extending each run over complete adjacent rows."""
    for plane, mask in enumerate(faces):
        for i in np.flatnonzero(np.any(mask, axis=1)):
            row = mask[i]
            # A previous rectangle may already have consumed part of this row.
            cuts = np.flatnonzero(np.diff(row, prepend=0, append=0))
            for j, end in zip(cuts[:-1], cuts[1:]):
                sign = row[j]
                if not sign:
                    continue
                matches = (mask[i+1:, j:end] == sign).all(axis=1)
                stop = i+1 + (len(matches) if matches.all() else np.argmin(matches))
                mask[i+1:stop, j:end] = 0
                yield plane, i, j, stop, end, sign


def _quads(grid):
    for axis in range(3):
        # Cyclic permutation makes local row × column point along +axis.
        axes = (axis, (axis+1) % 3, (axis+2) % 3)
        padded = np.pad(grid.transpose(axes), ((1, 1), (0, 0), (0, 0))).astype(np.int8)
        # A transition from occupied to empty has positive outward normal.
        rectangles = list(_rectangles(padded[:-1] - padded[1:]))
        if not rectangles:
            continue
        k, a, b, c, d, sign = np.asarray(rectangles, np.int32).T
        q = np.empty((len(k), 4, 3), np.int32)
        q[:, :, axes[0]] = k[:, None]
        q[:, :, axes[1]] = np.stack([a, c, c, a], axis=1)
        q[:, :, axes[2]] = np.stack([b, b, d, d], axis=1)
        q[sign < 0] = q[sign < 0, ::-1]
        yield q


def _triangulate(quads, shape):
    """Share lattice corners. Split T-junctions along neighboring rectangles."""
    lattice = tuple(n+1 for n in shape)
    corner = np.ravel_multi_index(tuple(np.moveaxis(quads, 2, 0)), lattice)
    unique, inverse = np.unique(corner, return_inverse=True)
    vertices = np.column_stack(np.unravel_index(unique, lattice))

    # Walk each directed edge, including its start and excluding its end. Keep
    # all points that are a corner of *any* rectangle on the mesh.
    lengths = np.abs(np.roll(quads, -1, axis=1)-quads).sum(axis=2).ravel()
    strides = (np.roll(corner, -1, axis=1)-corner).ravel() // lengths
    edge = np.repeat(np.arange(len(lengths)), lengths)
    step = np.arange(len(edge)) - (np.cumsum(lengths)-lengths)[edge]
    samples = corner.ravel()[edge] + strides[edge]*step
    lookup = np.full(lattice, -1, np.int32)
    lookup.flat[unique] = np.arange(len(unique), dtype=np.int32)
    ids = lookup.ravel()[samples]
    keep = ids >= 0
    ids = ids[keep]
    counts = np.bincount(edge[keep]//4)

    regular = inverse.reshape(-1, 4)[counts == 4]
    triangles = regular[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    # A center fan preserves the exact same edge segments on both sides of
    # a split, without creating zero-area triangles along the straight edge.
    split = counts > 4
    if split.any():
        a = ids[np.repeat(split, counts)]
        b = np.roll(a, -1)
        end = np.cumsum(counts[split])
        b[end-1] = a[end-counts[split]]
        middle = np.repeat(len(vertices)+np.arange(split.sum()), counts[split])
        vertices = np.vstack((vertices, quads[split].mean(axis=1)))
        triangles = np.vstack((triangles, np.column_stack([a, b, middle])))
    return vertices, triangles.astype(np.int32)


def surface(grid, origin, pitch):
    """Return float32 vertices and int32 indexed triangles in world space.

    The origin is the minimum corner of the grid. No smoothing, hole filling,
    component removal or changes to the occupied region are applied.
    Edge-only and corner-only voxel contacts can yield non-manifold geometry.
    """
    grid, origin = np.asarray(grid), np.asarray(origin, float)
    if (grid.ndim != 3 or grid.dtype != bool or origin.shape != (3,)
            or not np.isfinite(origin).all() or not np.isfinite(pitch) or pitch <= 0):
        raise ValueError("Expected a boolean XYZ grid, finite corner origin and positive pitch")
    if not grid.any():
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.int32)
    vertices, triangles = _triangulate(np.concatenate(list(_quads(grid))), grid.shape)
    return (origin + vertices*float(pitch)).astype(np.float32), triangles


def load_grid(volumes, mode="multi"):
    """Decode the C-order, big-bit-order occupancy arrays in volumes.npz."""
    from .protocol import SHAPE

    with np.load(volumes, allow_pickle=False) as data:
        packed = data[mode]
    n = int(np.prod(SHAPE))
    if packed.dtype != np.uint8 or packed.shape != ((n+7)//8,):
        raise ValueError("Expected a packed occupancy array matching the protocol")
    return np.unpackbits(packed, count=n).reshape(SHAPE).astype(bool)


def write_usda(path, vertices, triangles):
    """Save a standalone static triangle mesh with exact USD physics collision."""
    path = Path(path)
    if not len(vertices) or not len(triangles):
        raise ValueError("Cannot export an empty collider")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write('''#usda 1.0
(
    defaultPrim = "Scene"
    metersPerUnit = 1
    upAxis = "Z"
)

def Mesh "Scene" (
    prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
)
{
    bool physics:collisionEnabled = true
    token physics:approximation = "none"
    uniform token subdivisionScheme = "none"
    uniform token orientation = "rightHanded"
    point3f[] points = [
''')
        stream.write(",\n".join("        (%.9g, %.9g, %.9g)" % tuple(p) for p in vertices))
        stream.write("\n    ]\n    int[] faceVertexCounts = [")
        stream.write(", ".join(["3"]*len(triangles)))
        stream.write("]\n    int[] faceVertexIndices = [\n")
        stream.write(",\n".join("        %d, %d, %d" % tuple(t) for t in triangles))
        stream.write("\n    ]\n}\n")


def main():
    from .protocol import ORIGIN, PITCH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volumes", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("one", "multi", "truth"), default="multi")
    args = parser.parse_args()
    vertices, triangles = surface(load_grid(args.volumes, args.mode), ORIGIN, PITCH)
    write_usda(args.output, vertices, triangles)
    print(f"{args.mode} · {len(vertices)} vertices · {len(triangles)} triangles · {args.output}")


if __name__ == "__main__":
    main()
