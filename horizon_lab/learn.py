"""Fit and replay V39 event-conditioned offline Double Q and its ablation."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from reach_lab.learn import calibrate
from . import critic, experience


SEED = 39084
STEPS, WARMUP, PERIOD = 4800, 400, 100
GAMMA = .96


def validate(data):
    x, y, ids = data['x'], data['y'], data['successors']
    if (x.shape != (len(x), critic.WIDTHS[0]) or y.shape != (len(x), 12)
            or ids.shape != (len(x), experience.BRANCHES+1)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or (ids < -1).any() or (ids >= len(x)).any()):
        raise ValueError('Invalid V39 replay dimensions or values')
    p, k = np.where(ids >= 0)
    child = ids[p, k]
    if (np.any(y[p, 7] != y[child, 7]) or np.any(y[p, 6] != y[child, 6])
            or np.any(y[p, 8] != y[child, 8]+1)
            or np.any((y[:, 5] == 1) & (y[:, 6] != 0))
            or np.any(y[:, 4] != (ids < 0).all(1))):
        raise ValueError('Invalid Bellman successor or split leakage')


def score(weights, data, split, rows=False):
    y = data['y']
    mask = (y[:, 6] == experience.GROUPS.index(split)) & (y[:, 5] == 0)
    x, y = data['x'][mask], y[mask]
    q, risk, contact = critic.predict(weights, x)
    terminal = y[:, 4] == 1
    out = dict(decisions=len(y), episodes=int(terminal.sum()), successes=int(y[:, 2].sum()),
               breaches=int(y[:, 1].sum()), pair_contacts=int(y[:, 3].sum()),
               utility_mae=float(np.abs(y[terminal, 0]-q[terminal]).mean()),
               risk_brier=float(np.mean((y[:, 1]-risk)**2)), risk_mean=float(risk.mean()),
               prior_brier=float(np.mean((y[:, 1]-1./(1.+np.exp(-critic.prior(x))))**2)),
               nominal_brier=float(np.mean((y[:, 1]-(critic.prior(x) > 0.))**2)))
    if weights['events']:
        out['event_brier'] = float(np.mean((y[:, 3]-contact)**2))
    if rows:
        out.update(cases=y[:, 7].astype(int).tolist(), breach=y[:, 1].astype(int).tolist(),
                   probability=risk.tolist(), terminal_q=q[terminal].tolist(),
                   utility=y[terminal, 0].tolist())
    return out


def export(net, events):
    w = dict(events=np.asarray(int(events)), calibration=np.array([1., 0.]))
    for i in range(3):
        w[f'w{i}'] = net[2*i].weight.detach().numpy().copy()
        w[f'b{i}'] = net[2*i].bias.detach().numpy().copy()
    return w


def backup(online, lagged, candidates, reward):
    import torch
    q = online[candidates.clamp_min(0)].masked_fill(candidates < 0, -torch.inf)
    best = candidates.gather(1, q.argmax(1, keepdim=True)).flatten()
    return reward+GAMMA*lagged[best].clamp(-critic.BOUND, critic.BOUND)


def fit(data, events):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    a, b, c, d = critic.WIDTHS
    net = nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c), nn.SiLU(), nn.Linear(c, d))
    lagged = deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=.00125)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00007)
    x = torch.tensor(data['x'])
    y = torch.from_numpy(data['y'])
    prior = torch.from_numpy(critic.prior(data['x']))
    ids = torch.from_numpy(data['successors'])
    if not events:
        x[:, critic.BASE:] = 0.
    train = y[:, 6] == 0
    terminal = y[:, 4] == 1
    measured = y[:, 5] == 0
    parents = torch.where(train & ~terminal)[0]
    reward = y[:, 0]
    target = reward.clone()
    pools = {(warm, real): torch.where(train & (measured == real) & (terminal if warm else train))[0]
             for warm in (True, False) for real in (True, False)}
    best, trace = np.inf, []
    losses = np.zeros(3)
    # Predictions used in Bellman targets are computed on train rows only.
    train_ids = torch.where(train)[0]
    for step in range(1, STEPS+1):
        if step > WARMUP and (step-1) % PERIOD == 0:
            if step == WARMUP+1:
                lagged.load_state_dict(net.state_dict())
            with torch.no_grad():
                def values(model):
                    q = torch.zeros_like(reward)
                    q[train_ids] = model(x[train_ids])[:, 0]
                    return q
                target[parents] = backup(values(net), values(lagged), ids[parents], reward[parents])
                lagged.load_state_dict(net.state_dict())
        def sample(real, count):
            pool = pools[step <= WARMUP, real]
            return pool[torch.randint(len(pool), (count,))]
        selected = torch.cat([sample(True, 64), sample(False, 128)])
        logged = selected[:64]
        q, correction, event = net(x[selected]).unbind(1)
        qloss = nn.functional.smooth_l1_loss(q, target[selected], beta=.25)
        risk = prior[logged]+1.5*torch.tanh(correction[:64])
        rloss = nn.functional.binary_cross_entropy_with_logits(risk, y[logged, 1])
        eloss = nn.functional.binary_cross_entropy_with_logits(event[:64], y[logged, 3])
        opt.zero_grad(set_to_none=True)
        (qloss+.32*rloss+(.10*eloss if events else 0.)).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.)
        opt.step()
        schedule.step()
        losses += [qloss.item(), rloss.item(), eloss.item() if events else 0.]
        if step % 200 == 0:
            w = export(net, events)
            metrics = score(w, data, 'validation')
            cost = metrics['utility_mae']+metrics['risk_brier']
            trace.append(dict(step=step, losses=(losses/200).tolist(), validation=metrics, score=cost))
            losses[:] = 0.
            if step > WARMUP and cost < best:
                best, weights, chosen = cost, w, step
    val = (data['y'][:, 6] == 1)
    raw = critic.predict(weights, data['x'][val], calibrated=False)[1]
    weights['calibration'] = calibrate(raw, data['y'][val, 1])
    return weights, dict(events=events, seed=SEED, steps=STEPS, warmup=WARMUP,
                         period=PERIOD, gamma=GAMMA, selected=chosen, history=trace)


def run(root, publish=False, full=False):
    if publish:
        root.mkdir(parents=True, exist_ok=False)
        data, meta = experience.build()
        validate(data)
        np.savez_compressed(root/'replay.npz', **data)
        meta.update(sha256=digest(root/'replay.npz'))
        save(root/'replay.json', meta)
    else:
        meta = read(root/'replay.json')
        if digest(root/'replay.npz') != meta['sha256'] or experience.sources()[1] != meta['manifests']:
            raise ValueError('Changed replay archive')
        with np.load(root/'replay.npz', allow_pickle=False) as z:
            data = dict(z)
        validate(data)
        if full:
            fresh, manifest = experience.build()
            compare(dict(manifest, sha256=meta['sha256']), meta, 'manifest')
            for key, value in fresh.items():
                np.testing.assert_allclose(value, data[key], atol=1.e-6)
    results = {}
    for name in ('weights', 'no_event'):
        path = root/f'{name}.npz'
        if publish or full:
            w, history = fit(data, name == 'weights')
            if publish:
                np.savez(path, **w)
                save(path.with_suffix('.json'), dict(history, sha256=digest(path)))
            else:
                compare(dict(history, sha256=digest(path)), read(path.with_suffix('.json')), name)
                for key, value in critic.load(path).items():
                    np.testing.assert_allclose(w[key], value, atol=1.e-6)
        info = read(path.with_suffix('.json'))
        best = min((r for r in info['history'] if r['step'] > WARMUP), key=lambda r: r['score'])
        if info['selected'] != best['step'] or digest(path) != info['sha256']:
            raise ValueError('Invalid validation selection or checkpoint')
        print(name, 'selected', info['selected'], flush=True)
    for name in ('weights', 'no_event'):
        w = critic.load(root/f'{name}.npz')
        results[name] = {group: score(w, data, group, rows=group == 'test')
                         for group in experience.GROUPS}
        print(name, score(w, data, 'test'), flush=True)
    if publish:
        save(root/'scores.json', results)
    else:
        compare(results, read(root/'scores.json'), 'scores')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--publish', action='store_true')
    mode.add_argument('--full', action='store_true')
    args = cli.parse_args()
    run(args.root, args.publish, args.full)
