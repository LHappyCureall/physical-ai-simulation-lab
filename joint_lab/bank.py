"""The V12 structured model. Infer a distribution over plausible physical rollouts.

Each hypothesis fixes a drag coefficient and solves for a compatible mass.
Only marker histories enter the context features. No ground truth parameters,
future responses or goals enter the hypothesis weights.
"""
import numpy as np
from scene_lab.motion_fit import fit
from scene_lab.motion_protocol import THICKNESS
from .baselines import known
from .protocol import HZ, STRIDE, PREFIX

DRAG = np.linspace(0., 3.5, 15)
D = len(DRAG)


def _geometry(points):
    m = fit(points)
    if m["kind"] == "unknown":
        m.update(kind="slide", axis=[0., -1.])
    return m


def hypotheses(probe):
    obs = np.asarray(probe, dtype=float)
    if obs.ndim != 4 or obs.shape[1:] != (5, 2, 2) or not np.isfinite(obs).all():
        raise ValueError("Expected five complete measurements of two tags")
    if np.min(np.linalg.norm(obs[:, 0, 1]-obs[:, 0, 0], axis=-1)) < .12:
        raise ValueError("Degenerate rest geometry")
    models = [_geometry(p) for p in obs]
    n = len(models)
    mid = np.array([complex(*m["center"]) for m in models])
    axis = np.array([complex(*(m["axis"] or [0., 0.])) for m in models])
    hinge = axis == 0
    pivot = np.array([complex(*(m["pivot"] or m["center"])) for m in models])
    arm = mid - pivot
    width = np.array([m["width"] for m in models])
    moment = (width**2+THICKNESS**2)/12 + abs(arm)**2
    # A generalized coordinate from the two painted points. For a hinge use
    # their least-squares rotation about the fitted pivot, for a rail the projection.
    xy = obs[..., 0] + 1j*obs[..., 1]
    radial = xy - pivot[:, None, None]
    angle = np.angle((radial*radial[:, :1].conj()).sum(-1))
    travel = ((xy - xy[:, :1]).mean(-1)*axis[:, None].conj()).real
    observed = np.where(hinge[:, None], angle, travel)
    centered = (observed - observed.mean(1, keepdims=True))[:, None, :]
    scale = np.where(hinge, np.linalg.norm(radial[:, 0], axis=1), np.sqrt(2.))
    f = -3.6j
    decay = 1.-DRAG/HZ
    # Iteratively update the arm direction inside the unit-mass response.
    # A free constant intercept removes a shared localization error.
    inv_m = np.full((n, D), .8)
    along = (axis.conj()*f).real[:, None]
    lever = arm.conj()[:, None]*f/moment[:, None]
    for _ in range(4):
        q = np.zeros_like(inv_m)
        v = np.zeros_like(q)
        path = [q]
        for k in range(PREFIX*STRIDE):
            rot = np.exp(-1j*q*inv_m)
            v = decay*(v+(along+(lever*rot).imag)/HZ)
            q = q+v/HZ
            if (k+1)%STRIDE == 0:
                path.append(q)
        response = np.stack(path, axis=-1)
        response -= response.mean(axis=-1, keepdims=True)
        inv_m = np.clip((response*centered).sum(-1)/(response**2).sum(-1).clip(1e-14), .4, 2.5)
    residual = 1000*scale[:, None, None]*(response*inv_m[..., None]-centered)
    sse = (residual**2).sum(-1)
    gap = sse-sse.min(axis=1, keepdims=True)
    mass = 1./inv_m
    # A compact network learns to weight competing futures using probe evidence.
    stats = np.stack([np.log1p(10*gap), (mass-1.25)*3,
                      np.broadcast_to(DRAG/1.75-1, mass.shape),
                      np.broadcast_to(DRAG == 0, mass.shape),
                      np.broadcast_to(hinge[:, None], mass.shape),
                      np.broadcast_to(np.log1p(10*sse.min(1, keepdims=True)), mass.shape)], -1)
    params = [dict(m, mass=float(mass[i, j]), drag=float(d))
              for i, m in enumerate(models) for j, d in enumerate(DRAG)]
    return stats.astype(np.float32), params


def candidates(points, actions):
    """[world, drag, plan, time, marker, xy], every trajectory is causal."""
    if len(points) != len(actions) or not np.allclose(actions[:, :, :4], [0, -3.6], atol=1e-6):
        raise ValueError("All candidates require the standard V11 pulse")
    features, models = hypotheses(points)
    paths = known(models, np.repeat(actions, D, axis=0))
    return features, paths.reshape(len(points), D, *paths.shape[1:]).astype(np.float32)
