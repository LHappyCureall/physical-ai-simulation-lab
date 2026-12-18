"""Small, fixed-size contact patches for oriented unions of equal box tiles.

Floor features are actual vertices. Pairwise narrow phase uses all 15
separating axes of each shortlisted box pair. Keeping only the four closest
tile centers per edge is an approximation for complex or deep overlaps.
Feature selection is discrete. Gradients pass through the chosen witnesses,
axes and gaps away from changes of contact topology.
"""
import torch

from pose_lab.geometry import CELL, HEIGHT


def _take(x, index):
    """Gather vectors along their penultimate dimension, including empty edges."""
    return x.gather(-2, index.unsqueeze(-1).expand(*index.shape, x.shape[-1]))


def _floor(relative, axes, valid, single):
    # Use world offsets so a translation does not affect tie breaking.
    dx, dy, dz = axes.unbind(-2)
    dx, dy, dz = dx*(CELL/2), dy*(CELL/2), dz*(HEIGHT/2)
    lower = torch.stack((-dx-dy, dx-dy, dx+dy, -dx+dy), dim=-2)
    corners = torch.cat((lower-dz.unsqueeze(-2), lower+dz.unsqueeze(-2)), dim=-2)
    corners = (relative.unsqueeze(-2)+corners.unsqueeze(-3)).flatten(-3, -2)
    keep = valid.unsqueeze(-1).expand(*valid.shape, 8).flatten(-2)
    xy, z = corners[..., :2], corners[..., 2]
    dz = z-z.masked_fill(~keep, 10.).amin(-1, keepdim=True)
    radius = xy.square().sum(-1)
    # On a horizontal patch start at an outer corner, not the first tile.
    first = radius.masked_fill(~keep | (dz > 1.e-7), -1.).argmax(-1, keepdim=True)
    if single:
        return _take(corners, first.expand(*first.shape[:-1], 4))
    # Vertices several millimetres above the lowest one are less desirable.
    weight = keep/(1.+(dz/.003).square())
    rays = xy-_take(xy, first)
    second = (weight*rays.square().sum(-1)).argmax(-1, keepdim=True)
    diagonal = _take(rays, second)
    area = diagonal[..., 0]*rays[..., 1]-diagonal[..., 1]*rays[..., 0]
    # The two sides of this diagonal provide distinct, non-collinear
    # support points even when an entire planar face is exactly level.
    third = (weight*area).argmax(-1, keepdim=True)
    fourth = (weight*area).argmin(-1, keepdim=True)
    return _take(corners, torch.cat((first, second, third, fourth), -1))


def _nearest(a, b, va, vb):
    k = a.shape[-2]
    d2 = (a.unsqueeze(-2)-b.unsqueeze(-3)).square().sum(-1)
    both = va.unsqueeze(-1) & vb.unsqueeze(-2)
    dist = d2.masked_fill(~both, float('inf')).flatten(-2)
    if k == 1:
        dist = torch.nn.functional.pad(dist, (0, 3), value=float('inf'))
    values, idx = dist.topk(4, dim=-1, largest=False)
    idx = idx.clamp(max=k*k-1)
    return _take(a, idx//k), _take(b, idx%k), torch.isfinite(values)


def _sat(a, b, delta):
    # a and b contain local coordinate axes expressed as world row vectors.
    # All tiles on one compound have the same rotation.
    cross = torch.linalg.cross(a.unsqueeze(-2), b.unsqueeze(-3)).flatten(-3, -2)
    axes = torch.cat((a, b, cross), dim=-2)
    squared = axes.square().sum(-1)
    axes = axes*torch.rsqrt(squared.clamp_min(1.e-12)).unsqueeze(-1)

    def support(frame):
        cos = (axes.unsqueeze(-2)*frame.unsqueeze(-3)).sum(-1).abs()
        return cos.sum(-1)*(CELL/2)+cos[..., 2]*((HEIGHT-CELL)/2)

    projected = (delta.unsqueeze(-2)*axes.unsqueeze(-3)).sum(-1)
    distance = projected.abs()-(support(a)+support(b)).unsqueeze(-2)
    distance = distance.masked_fill((squared <= 1.e-12).unsqueeze(-2), -1.e3)
    gap, axis = distance.max(-1)
    normal = _take(axes, axis)
    forward = (normal*delta).sum(-1, keepdim=True) >= 0.
    return torch.where(forward, normal, -normal), gap


def _feature(frame, direction):
    # Centroid of the supporting face, edge or vertex. Tiny projections onto
    # an axis are rounding noise for edge axes and parallel faces.
    dots = (frame.unsqueeze(-3)*direction.unsqueeze(-2)).sum(-1)
    sign = torch.where(dots.abs() > 1.e-6, dots.sign(), 0.)
    return ((frame.unsqueeze(-3)*sign.unsqueeze(-1)).sum(-2)*(CELL/2)
            +frame[..., None, 2, :]*sign[..., 2:]*((HEIGHT-CELL)/2))


def build(p, R, cells, valid, i, j, single=False):
    """Build [B,N,4,3] world floor vertices and [B,E,4,3] pair witnesses.

    Inputs are centers, local-to-world rotations, padded local XY offsets,
    tile validity and two fixed vectors of unordered body indices i<j.
    Pair normals point from the selected tile of j towards that of i.
    The signed gap is positive on separation, negative on penetration.
    Suppressed slots receive floor z=1 or pair gap=1 (metres).
    """
    axes = R.transpose(-2, -1)
    relative = cells[..., :1]*axes[..., None, 0, :]+cells[..., 1:]*axes[..., None, 1, :]
    floor = _floor(relative, axes, valid, single)+p.unsqueeze(-2)
    slot = torch.arange(4, device=p.device)
    enabled = slot == 0 if single else slot < 4
    use = valid.any(-1, keepdim=True) & enabled
    floor = torch.cat((floor[..., :2], floor[..., 2:].masked_fill(~use.unsqueeze(-1), 1.)), -1)
    centers = p.unsqueeze(-2)+relative
    a, b = axes.index_select(1, i), axes.index_select(1, j)
    x, y, live = _nearest(centers.index_select(1, i), centers.index_select(1, j),
                          valid.index_select(1, i), valid.index_select(1, j))
    normal, gap = _sat(a, b, x-y)
    # Keep the deepest retained candidate first, including in single mode.
    order = gap.masked_fill(~live, float('inf')).argsort(-1)
    live = live.gather(-1, order) & enabled
    gap = gap.gather(-1, order).masked_fill(~live, 1.)
    normal = _take(normal, order)
    point = .5*(_take(x+y, order)+_feature(b, normal)-_feature(a, normal))
    return floor, point, normal, gap
