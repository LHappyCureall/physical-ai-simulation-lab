"""Fit the V35 correction with paired one- and two-action objectives."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from . import residual as model
from .residual_data import records


STEPS = 2400
SEED = 35036
HORIZONS = ('single', 'recursive')
METRICS = ('target_mm', 'neighbor_mm', 'target_deg', 'neighbor_deg', 'drift_mae_mm')


def stroke_inputs(data):
    observed, commands, _, raw, _ = data
    # Slots 0 and 1 form the unobserved rollout. Slot 2 is a separate
    # one-step forecast initialized from a new image and material posterior.
    start = np.stack((observed[:, 1], raw[:, 0], observed[:, 2]), axis=1)
    return model.features(start, raw, commands[:, [0, 1, 1]])


def training_inputs(data):
    f, active = stroke_inputs(data)
    raw, truth = data[3:]
    expected = truth[:, [0, 1, 1]]
    diff = model.wrap(model.yaw(expected)-model.yaw(raw))
    residual = np.concatenate((expected[..., :2]-raw[..., :2], diff[..., None]), axis=-1)
    return f, active, residual/model.SCALE


def forecast(w, data):
    f, active = stroke_inputs(data)
    first = model.step(w, f[:, 0], active[:, 0], np.zeros_like(f[:, 0, :, :3]))
    carried = np.zeros_like(f[..., :3])
    carried[:, 1] = first
    offset = model.step(w, f, active, carried)*model.SCALE
    return model.apply(data[3], offset*w['gate'])


def metrics(data, pred):
    observed, _, _, _, truth = data
    expected = truth[:, [0, 1, 1]]
    d = 1000.*np.linalg.norm(pred[..., :2]-expected[..., :2], axis=-1)
    angle = np.abs(np.rad2deg(model.wrap(model.yaw(pred)-model.yaw(expected))))
    def drift(path):
        return 1000.*np.linalg.norm(path[..., 1:, :2]-observed[:, None, 0, 1:, :2], axis=-1).max(-1)
    error = np.stack((d[..., 0], d[..., 1:].mean(-1), angle[..., 0],
                      angle[..., 1:].mean(-1), np.abs(drift(pred)-drift(expected))), axis=-1)
    return np.stack((error[:, [0, 2]].mean(1), error[:, 1]), axis=1)


def score(mm):
    return float(np.mean(mm @ [1., 2., .25, .5, 0.]))


def validation(w, data):
    return score(metrics(data, forecast(w, data)))


def fit(train, val, control=False, steps=STEPS):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    f, active, y = [torch.tensor(x, dtype=torch.float32) for x in training_inputs(train)]
    net = nn.Sequential(nn.Linear(model.INPUTS+3, model.HIDDEN), nn.Tanh(),
                        nn.Linear(model.HIDDEN, 3), nn.Tanh())
    nn.init.zeros_(net[2].weight)
    nn.init.zeros_(net[2].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=.0025, weight_decay=.04)
    base = score(metrics(val, val[3]))
    best, selected, history = base, 0, []

    def export(gate):
        return dict(w=net[0].weight.detach().numpy().T.copy(), b=net[0].bias.detach().numpy().copy(),
                    v=net[2].weight.detach().numpy().T.copy(), c=net[2].bias.detach().numpy().copy(),
                    gate=np.array(gate))
    weights = export(0.)
    batch = 24
    for i in range(1, steps+1):
        if i in (steps//2, 3*steps//4):
            opt.param_groups[0]['lr'] *= .25
        idx = torch.randint(len(f), (batch,))
        x, mask, target = f[idx], active[idx], y[idx]
        zero = torch.zeros((batch, 3, 3))
        pred = []
        for slot in (0, 1, 2):
            prev = pred[0] if slot == 1 else zero
            action = net(torch.cat((x[:, slot], prev), dim=-1))
            pred.append(prev+mask[:, slot]*(action-prev))
        # Equal mass for the pair of single steps and the two-step endpoint.
        delta = torch.stack(pred, dim=1)-target
        errors = (torch.sqrt(.25+delta**2)-.5).mean((0, 2, 3))
        single = .5*(errors[0]+errors[2])
        loss = single if control else .5*(single+errors[1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if i % 100 == 0 or i == steps:
            scores = [base]+[validation(export(g), val) for g in model.GATES[1:]]
            k = int(np.argmin(scores))
            if scores[k] < best:
                weights, selected, best = export(model.GATES[k]), i, scores[k]
            history.append(dict(step=i, loss=float(loss.detach()), validation=scores))
    return weights, dict(control=control, steps=steps, selected=selected,
                         gate=float(weights['gate']), score=best, history=history)


def describe(errors):
    return {k: dict(zip(METRICS, map(float, values))) for k, values in zip(HORIZONS, errors.mean(0))}


def evaluate(data, models):
    result = {'native': metrics(data, data[3])}
    observed, commands, goal, raw, _ = data
    for name, w in models.items():
        predictions = []
        for s, u, g, p in zip(observed, commands, goal, raw):
            pair = model.correct(w, s[1], s[0], g, u[None], p[None, None, :2])
            last = model.correct(w, s[2], s[0], g, u[None, 1:], p[None, None, 2:])
            predictions.append(np.concatenate((pair[0, 0], last[0, 0])))
        pred = np.stack(predictions)
        np.testing.assert_allclose(pred, forecast(w, data), atol=1.e-9)
        result[name] = metrics(data, pred)
    return {name: dict(**describe(err), score=score(err)) for name, err in result.items()}


def training(root):
    if any((root/name).exists() for name in ('train.json', 'weights.npz', 'control.npz')):
        raise FileExistsError('Choose a new destination for this training run')
    root.mkdir(parents=True, exist_ok=True)
    train, train_meta = records('train')
    val, val_meta = records('validation')
    models = {}
    info = dict(steps=STEPS, seed=SEED, gates=model.GATES, history={},
                validation='Mean of singles and two-action endpoints. Target mm + 2*neighbor mm '
                           '+ .25*(target yaw degrees + 2*neighbor yaw degrees).',
                inputs=dict(train=train_meta, validation=val_meta))
    for name in ('rollout', 'control'):
        w, trace = fit(train, val, control=name == 'control')
        models[name] = w
        path = root/('weights.npz' if name == 'rollout' else 'control.npz')
        np.savez(path, **w)
        info['history'][name] = dict(**trace, weights_sha256=digest(path))
        print(name, trace['selected'], trace['gate'], trace['score'], flush=True)
    info.update(training_scores=evaluate(train, models), validation_scores=evaluate(val, models))
    save(root/'train.json', info)
    print('Validation', info['validation_scores'], flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    training(args.out)
