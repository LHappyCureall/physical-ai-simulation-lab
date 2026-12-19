"""V30 receding-horizon control. Share the beam and risk model across devices."""
import numpy as np

from coupled_lab import planner as beam
from object_lab.planner import allowed
from .robot import MODES


def load_models(path):
    return (*beam.load_models(path), {})


def _runner(models, layout):
    from .gpu import Runner
    _, weights, cache = models
    key = (len(layout), max(map(len, layout)))
    if key not in cache:
        cache[key] = Runner(layout, weights)
    return cache[key]


def warmup(models, inferred):
    return _runner(models, inferred).timings


def refine(queue, gradient):
    """Projected descent in normalized tool coordinates with fixed approach X."""
    if gradient.shape != queue.shape or not np.isfinite(gradient).all():
        raise ValueError('Invalid trajectory gradient')
    # Per-axis trust radii in metres or seconds. Keep approach and stroke bounds.
    radius = np.array([0., .005, .008, .005, .025])
    g = radius*gradient
    steps, options = [], []
    norm = np.max(np.abs(g))
    if norm > 1.e-12:
        for alpha in (1., .5, .25, .125, .0625):
            cmd = queue-alpha*radius*(g/norm)
            cmd[:, 4] = cmd[:, 4].clip(.34, .46)
            cmd[:, 2] = cmd[:, 2].clip(cmd[:, 0]+.045, np.minimum(cmd[:, 0]+.137, .643))
            cmd[:, 1] = cmd[:, 1].clip(-.115, .115)
            cmd[:, 3] = cmd[:, 3].clip(np.maximum(-.115, cmd[:, 1]-.030),
                                       np.minimum(.115, cmd[:, 1]+.030))
            if (allowed(cmd).all() and ((cmd-queue)*gradient).sum() < 0.
                    and not any(np.array_equal(old, cmd) for old in options)):
                steps.append(alpha)
                options.append(cmd)
    return steps, np.asarray(options).reshape(-1, *queue.shape)


def _optimize(runner, observed, goal, origin, layout, points, weights, proposal):
    queues, paths, count = proposal
    costs = beam._costs(paths, origin, goal, layout)
    best = int(costs['joint_m'].argmin())
    gradient = runner.gradient(queues[best], paths[best], goal, origin, costs['destinations_m'][best])
    steps, candidates = refine(queues[best], gradient)
    base_count = len(queues)
    if len(steps):
        # Certify descent against the original nonlinear, discrete risk objective.
        current = np.broadcast_to(observed, (len(steps), len(points), *observed.shape))
        stages = []
        for cmd in candidates.transpose(1, 0, 2):
            current = runner.predict(current, cmd, layout, points, weights)
            stages.append(current)
            count += len(current)
        queues = np.concatenate((queues, candidates))
        paths = np.concatenate((paths, np.stack(stages, axis=2)))
    record = dict(base_count=base_count, incumbent=best, gradient=gradient.tolist(), steps=steps)
    return (queues, paths, count), record


def plan(observed, goal, remaining, models, inferred, mode, history):
    if (mode not in MODES or not np.isfinite(observed).all()
            or remaining not in (1, 2, 3) or len(history) != 3-remaining):
        raise ValueError('Invalid V30 observation, policy or history')
    old, weights, cache = models
    if not history:
        return beam.guard.plan(observed, goal, remaining, old, inferred, 'risk', history)
    z, posterior = beam.update(history, inferred, old[0][0])
    mass, friction = beam.CENTER+z[0, 0, :2]*beam.WIDTH
    props = dict(estimated_mass=float(mass), estimated_friction=float(friction), hypotheses=posterior.tolist())
    if np.linalg.norm(observed[0, :2]-goal) < .007 or observed[0, 0]+.008 > goal[0]:
        return dict(commands=[], reason='within tolerance or below minimum forward stroke', **props)
    points = beam._points(z, posterior)
    origin = history[0][0]
    runner = None if mode == 'cpu' else _runner(models, inferred)
    if runner is not None:
        runner.record = mode == 'adjoint'
    try:
        proposal = beam._search(observed, goal, remaining, origin, inferred, points, weights,
                                predictor=runner.predict if runner is not None else beam._predict)
        if proposal is None:
            return dict(commands=[], reason='outside workspace', **props)
        if mode == 'adjoint':
            runner.record = False
            proposal, record = _optimize(runner, observed, goal, origin, inferred, points, weights, proposal)
    finally:
        if runner is not None:
            import torch
            torch.cuda.synchronize()
            runner.tapes.clear()
            runner.record = False
    queues, paths, count = proposal
    costs = beam._costs(paths, origin, goal, inferred)
    objective = 'target' if mode == 'target' else 'joint'
    pick = int(costs[objective+'_m'].argmin())
    if mode == 'adjoint':
        gain = costs['joint_m'][record['incumbent']]-costs['joint_m'][pick]
        props['optimization'] = dict(**record, accepted=pick>=record['base_count'], gain_m=float(gain))
    delta = paths[pick, :, 0, 0, :2]-paths[pick, 0, 0, 0, :2]
    rms = np.sqrt(np.sum(delta**2, axis=-1) @ beam.PROB)
    log = dict(mode=objective, selected=pick, target_index=int(costs['target_m'].argmin()),
               points=points[:, 0, :2].tolist(), queues=queues.tolist(), paths=paths.tolist(),
               selected_paths=paths[pick].tolist(), **{k: v.tolist() for k, v in costs.items()})
    return dict(commands=queues[pick].tolist(), predicted=paths[pick, 0].tolist(),
                cost_m=float(costs[objective+'_m'][pick]), evaluated=int(count*len(points)),
                sigma_mm=float(1000*rms), coupled=log, **props)
