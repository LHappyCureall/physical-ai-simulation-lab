"""V36 Dyna fitted Q learning with a next-endpoint risk head.

Usage: python -m reach_lab.learn train NEW_DIR
       python -m reach_lab.learn audit reference/reach/learning [--full]
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from .value import infer, load, predict, WIDTHS


STEPS = 6400
SEED = 36047
PERIOD = 100
WARM = 400
EVAL = 200


def sigmoid(x):
    return 1./(1.+np.exp(-x.clip(-40., 40.)))


def logit(p):
    p = p.clip(1.e-8, 1.-1.e-8)
    return np.log(p)-np.log1p(-p)


def calibrate(raw, y):
    """Regularized Platt scaling. Only the validation layouts contribute."""
    a, b = np.meshgrid(np.linspace(.4, 1.6, 25), np.linspace(-1., 1., 21))
    scores = a[..., None]*logit(raw)+b[..., None]
    cost = (np.logaddexp(0., scores)-scores*y).mean(-1)+.035*((a-1.)**2+b**2)
    k = np.unravel_index(cost.argmin(), cost.shape)
    return np.array([a[k], b[k]])


def score(w, x, y):
    """Evaluate one-step risk and terminal utility on physical endpoints."""
    q, prob = predict(w, x.reshape(-1, x.shape[-1]))
    _, raw = predict(w, x.reshape(-1, x.shape[-1]), False)
    terminal = q[1::2]
    risk = y[:, :, 1].ravel()
    abserr = np.abs(terminal-y[:, 1, 0])
    central = (x[..., 35].ravel() > 1.).astype(float)
    return dict(episodes=len(x), next_breaches=int(risk.sum()), terminal_hits=int(y[:, 1, 2].sum()),
                terminal_mae=float(abserr.mean()), brier=float(np.mean((risk-prob)**2)),
                brier_raw=float(np.mean((risk-raw)**2)),
                brier_nominal=float(np.mean((risk-central)**2)),
                risk_mean=float(prob.mean()), observed_mean=float(risk.mean()),
                rows=dict(terminal_utility=y[:, 1, 0].tolist(), terminal_q=terminal.tolist(),
                          actual_breach=risk.tolist(), probability=prob.tolist()))


def choice(scores, values):
    """Maximize over proposed successor actions, never over relabelled goals."""
    return values.gather(1, scores.argmax(1, keepdim=True)).squeeze(1)


def export(model):
    w = {'calibration': np.array([1., 0.])}
    for i in range(3):
        w[f'w{i}'] = model[2*i].weight.detach().cpu().numpy().copy()
        w[f'b{i}'] = model[2*i].bias.detach().cpu().numpy().copy()
    return w


def fit(replay, dyna=True):
    import copy
    import torch
    from torch import nn
    from .experience import GAMMA, BRANCHES

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    net = nn.Sequential(nn.Linear(WIDTHS[0], WIDTHS[1]), nn.SiLU(),
                        nn.Linear(WIDTHS[1], WIDTHS[2]), nn.SiLU(),
                        nn.Linear(WIDTHS[2], WIDTHS[3]))
    fixed = copy.deepcopy(net).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0015)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.00008)
    data = {k: torch.from_numpy(x) for k, x in replay.items()
            if k.endswith(('_train', '_parent', '_leaf', '_alternate'))}
    features, labels = data['x_train'], data['y_train']
    n = len(features)
    if dyna:
        # One decision per parent plus a list of possible continuations.
        # The B+1 column of each synthetic leaf group is a hindsight label.
        more, leaf = data['x_alternate'], data['x_leaf']
        actions = torch.cat([torch.cat([features[:, 1:2], more[:, :BRANCHES]], 1),
                             torch.cat([leaf[:, :, :BRANCHES], leaf[:, :, :1]], 2).flatten(0, 1)], 0)
        x = torch.cat((features[:, 0], data['x_parent'].flatten(0, 1),
                       features[:, 1], more.flatten(0, 1), leaf.flatten(0, 2)))
        y = torch.cat((labels[:, 0], data['y_parent'].flatten(0, 1), labels[:, 1],
                       data['y_alternate'].flatten(0, 1), data['y_leaf'].flatten(0, 2)))
    else:
        # Logged-policy control. Only its recorded successor is backed up.
        actions = features[:, 1:2]
        x, y = features.transpose(0, 1).flatten(0, 1), labels.transpose(0, 1).flatten(0, 1)
    parent_count = len(actions)
    reward, risk = y[:, 0], y[:, 1]
    target = reward.clone()
    sample = lambda a, b, k: torch.randint(a, b, (k,))
    trace, best, best_loss, sums = [], None, np.inf, np.zeros(2)
    for step in range(1, STEPS+1):
        if step > WARM and (step-1) % PERIOD == 0:
            # Online selection, lagged evaluation. The first target snapshot
            # is seeded by the terminal warm-up, then lagged one block.
            if step == WARM+1:
                fixed.load_state_dict(net.state_dict())
            with torch.no_grad():
                next_q = choice(net(actions)[..., 0], fixed(actions)[..., 0])
                target[:parent_count] = reward[:parent_count] + GAMMA*next_q.clip(-1.5, 1.)
                fixed.load_state_dict(net.state_dict())
        if dyna:
            ids = torch.cat([sample(parent_count, parent_count+n, 32),
                             sample(parent_count+n, len(x), 96)])
            if step > WARM:
                ids = torch.cat([ids, sample(0, n, 16), sample(n, parent_count, 48)])
            else:
                ids = torch.cat([ids, sample(parent_count+n, len(x), 64)])
        else:
            ids = sample(n if step <= WARM else 0, len(x), 192)
        q, logits = net(x[ids]).unbind(-1)
        qloss = nn.functional.smooth_l1_loss(q, target[ids], beta=.25)
        rloss = nn.functional.binary_cross_entropy_with_logits(logits, risk[ids])
        optimizer.zero_grad(set_to_none=True)
        (qloss+.35*rloss).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.)
        optimizer.step()
        scheduler.step()
        sums += float(qloss.detach()), float(rloss.detach())
        if not step % EVAL:
            candidate = export(net)
            dev = score(candidate, replay['x_validation'], replay['y_validation'])
            cost = dev['terminal_mae'] + dev['brier_raw']
            trace.append(dict(step=step, mean_q_loss=float(sums[0]/EVAL),
                              mean_risk_loss=float(sums[1]/EVAL), selection=cost,
                              terminal_mae=dev['terminal_mae'], brier=dev['brier_raw']))
            if step > WARM and cost < best_loss:
                best, best_loss, selected = candidate, cost, step
            sums[:] = 0.
    _, raw = predict(best, replay['x_validation'].reshape(-1, WIDTHS[0]), False)
    best['calibration'] = calibrate(raw, replay['y_validation'][..., 1].ravel())
    return best, dict(dyna=dyna, selected=selected, steps=STEPS, warmup=WARM, seed=SEED,
                      batch=192, target_period=PERIOD, target_updates=(STEPS-WARM)//PERIOD,
                      calibration=best['calibration'].tolist(), history=trace)


def evaluate(root, data):
    results = {}
    for name in ('weights', 'logged'):
        w = load(root/f'{name}.npz')
        results[name] = {group: score(w, data['x_'+group], data['y_'+group])
                         for group in ('train', 'validation', 'test')}
    return results


def save_training(root, data):
    from object_lab.score import save
    from .experience import digest
    # Seal both checkpoints before measuring the held-out test layouts.
    for name in ('weights', 'logged'):
        w, history = fit(data, dyna=name == 'weights')
        path = root/f'{name}.npz'
        np.savez(path, **w)
        history.update(sha256=digest(path), replay_sha256=digest(root/'replay.npz'))
        save(root/f'{name}.json', history)
        print('Selected', name, history['selected'], flush=True)
    scores = evaluate(root, data)
    save(root/'scores.json', scores)
    for name, results in scores.items():
        print(name, {k: v for k, v in results['test'].items() if k != 'rows'}, flush=True)


def train(root):
    from object_lab.score import save
    from .experience import build, digest
    root.mkdir(parents=True, exist_ok=False)
    data, meta = build()
    np.savez_compressed(root/'replay.npz', **data)
    meta.update(sha256=digest(root/'replay.npz'))
    save(root/'replay.json', meta)
    save_training(root, data)


def validate_replay(data):
    from .experience import BRANCHES
    groups = dict(train=(64, 2), validation=(16, 2), test=(16, 2), parent=(64, BRANCHES),
                  leaf=(64, BRANCHES, BRANCHES+1), alternate=(64, BRANCHES+1))
    if set(data) != {p+'_'+k for p in ('x', 'y') for k in groups}:
        raise ValueError('Unexpected experience fields')
    for group, axes in groups.items():
        x, y = data['x_'+group], data['y_'+group]
        if (x.shape != (*axes, WIDTHS[0]) or y.shape != (*axes, 3)
                or x.dtype != np.float32 or y.dtype != np.float32
                or not np.isfinite(x).all() or not np.isfinite(y).all()
                or (np.abs(x) > 3.).any() or not np.isin(y[..., 1:], (0., 1.)).all()
                or (y[..., 1:].sum(axis=-1) > 1.).any()):
            raise ValueError('Invalid experience arrays in '+group)
        expected = np.array([1., 0.]) if group in ('train', 'validation', 'test') else float(group == 'parent')
        if not (x[..., 0] == expected).all() or (x[..., 0]*y[..., 2]).any():
            raise ValueError('Invalid time or success label in '+group)


def audit(root, full=False):
    """Recheck archived inputs, labels, selected checkpoints and calibration."""
    from pose_lab.audit import compare, read
    from .experience import build, digest, sources, BRANCHES
    root = Path(root)
    meta = read(root/'replay.json')
    expected = sources()
    expected.update(sha256=digest(root/'replay.npz'), observed_decisions=192,
                    imagined_decisions=64*BRANCHES*(BRANCHES+2),
                    hindsight_terminals=64*(BRANCHES+1))
    compare({k: v for k, v in meta.items() if k != 'solver'}, expected, 'V34 episodes')
    counts = meta['solver']
    if (counts['ticks'] != 60*(192+2*expected['imagined_decisions'])
            or not 0 <= counts['unconverged'] <= counts['ticks']
            or any(not 0 <= counts[k] <= expected['imagined_decisions'] for k in ('side', 'reverse'))):
        raise ValueError('Invalid solver evidence')
    with np.load(root/'replay.npz', allow_pickle=False) as f:
        data = dict(f)
    validate_replay(data)
    if full:
        replay, provenance = build()
        compare(provenance, {k: v for k, v in meta.items() if k != 'sha256'}, 'V36 generation')
        for k, values in data.items():
            np.testing.assert_allclose(replay[k], values, atol=1.e-6, rtol=1.e-6, err_msg=k)
    scores = evaluate(root, data)
    for name in ('weights', 'logged'):
        path = root/f'{name}.npz'
        trace = read(path.with_suffix('.json'))
        history = trace['history']
        if [r['step'] for r in history] != list(range(EVAL, STEPS+1, EVAL)):
            raise ValueError('Incomplete critic training history')
        for r in history:
            metrics = [r[k] for k in ('mean_q_loss', 'mean_risk_loss', 'terminal_mae', 'brier', 'selection')]
            if (not np.isfinite(metrics).all() or min(metrics) < 0.
                    or abs(r['terminal_mae']+r['brier']-r['selection']) > 1.e-9):
                raise ValueError('Invalid validation criterion')
        chosen = min((r for r in history if r['step'] > WARM), key=lambda r: r['selection'])
        score_row = scores[name]['validation']
        np.testing.assert_allclose([chosen['terminal_mae'], chosen['brier']],
                                   [score_row['terminal_mae'], score_row['brier_raw']], atol=1.e-5)
        w = load(path)
        _, raw = predict(w, data['x_validation'].reshape(-1, WIDTHS[0]), False)
        cal = calibrate(raw, data['y_validation'][..., 1].ravel())
        np.testing.assert_allclose(cal, w['calibration'], atol=1.e-7)
        wanted = dict(dyna=name == 'weights', steps=STEPS, seed=SEED, batch=192, warmup=WARM,
                      selected=chosen['step'], target_period=PERIOD, target_updates=(STEPS-WARM)//PERIOD,
                      calibration=cal.tolist(), replay_sha256=expected['sha256'], sha256=digest(path))
        compare({k: v for k, v in trace.items() if k != 'history'}, wanted, name)
        if full:
            generated, runs = fit(replay, dyna=name == 'weights')
            compare(runs, {k: v for k, v in trace.items() if not k.endswith('sha256')}, name)
            for key, value in w.items():
                np.testing.assert_allclose(generated[key], value, atol=1.e-6, rtol=1.e-6, err_msg=key)
    compare(scores, read(root/'scores.json'), 'Unseen execution diagnostics')
    return scores


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('task', choices=('train', 'audit'))
    cli.add_argument('root', type=Path)
    cli.add_argument('--full', action='store_true', help='Regenerate Dyna replay and both fits on CPU')
    args = cli.parse_args()
    if args.task == 'train':
        train(args.root)
    else:
        audit(args.root, args.full)
        print('Verified V36 execution replay, critic selection, calibration and scores')
