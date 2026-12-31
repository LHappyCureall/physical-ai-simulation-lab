"""V159. Learn signed angular corrections from visual feedback and extreme turns."""
from argparse import ArgumentParser

import numpy as np
import torch
from torch import nn

from belief_lab.spin_fit import INPUTS, distance, labels
from brake_lab.spin import between
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import spin
from .spin_windows import DIR, checked, join, masks

EPOCHS, SEED = 32, 159061


def records():
    d = join(checked(DIR))
    parent = spin.prior.load()
    parts = [spin.signals(parent, *(d[k][i:i+256] for k in INPUTS))
             for i in range(0, len(d['h']), 256)]
    s = {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}
    o = spin.observe(*(d[k] for k in spin.PAST), d['props'])
    baseline = spin.prior.predict(parent, s, o)
    valid = d['h'][:, None] > np.arange(4)
    groups = {k: v[:, None] & valid for k, v in masks(d).items()}
    return d, s, o, baseline, groups


def replay_indices(mask, severe, step):
    """Replay a window once if an eligible step or endpoint exceeds 30 degrees."""
    rare = mask & (severe | (abs(step) > spin.TAIL))
    base = np.flatnonzero(mask[:, 0])
    extra = np.flatnonzero(rare.any(1))
    return np.r_[base, extra], rare


def normalize(x, keep, odd):
    mu = x[keep].mean(0)
    mu[:odd] = 0.
    sd = np.sqrt(((x[keep]-mu)**2).mean(0)).clip(.03)
    sign = np.where(np.arange(x.shape[2]) < odd, -1., 1.)
    return dict(mu=mu, sd=sd, sign=sign)


def fit(x, o, target, turns, events, valid, seed):
    torch.manual_seed(seed)

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32)

    norm = dict(x=normalize(x, valid, spin.ODD_X),
                eye=normalize(o['eye'], valid[:, :1] & o['mask'], spin.ODD_S))
    normalized = {k: tensor(spin.scale(t, **norm[k]))
                  for k, t in [('x', x), ('eye', o['eye'])]}
    eye_mask = tensor(np.tile(o['mask'], (2, 1)))
    order, rare = replay_indices(valid, events[..., 1], turns)
    ids = torch.tensor(order)
    # Keep the aggregate rare-window weight to 1.5, and mask all padded targets.
    weight = tensor(valid*np.where(rare.any(1, keepdims=True), .75, 1.)*[1., 1.1, 1.25, 1.5])
    goal, event = tensor(target), tensor(events)
    w = spin.WIDTH
    eye = nn.Linear(spin.NS, 2*w)
    update = nn.Linear(w, w, bias=False)
    body = nn.RNN(spin.NX, w, batch_first=True)
    head = nn.Linear(w, spin.OUTPUT)
    with torch.no_grad():
        head.bias[2:] = tensor([-1.1, -2.9, -.7])
    params = [p for mod in (eye, update, body, head) for p in mod.parameters()]
    opt = torch.optim.AdamW(params, lr=.002, weight_decay=.06)
    history = []
    for _ in range(EPOCHS):
        losses = []
        for i in ids[torch.randperm(len(ids))].split(224):
            j = torch.cat((i, i+len(x)))
            obs, gate = eye(normalized['eye'][j]).chunk(2, dim=-1)
            gains = gate.sigmoid()*eye_mask[j, :, None]
            hidden = torch.zeros_like(obs[:, 0])
            for k in range(obs.shape[1]):
                cue = (obs[:, k]+update(hidden)).tanh()
                hidden = hidden+gains[:, k]*(cue-hidden)
            f, r = head(body(normalized['x'][j], hidden[None])[0]).chunk(2)
            y = .5*(f+r*tensor([-1., -1., 1., 1., 1.]))
            step = 20.*y[..., 1].tanh()
            estimate = (12.*y[..., 0].tanh()+step.cumsum(1)).clamp(-65., 65.)
            error = estimate-goal[i]
            increment = torch.diff(error, dim=1, prepend=torch.zeros_like(error[:, :1]))

            def circular(a):
                return (.001+2.*(1.-torch.deg2rad(a).cos())).sqrt()

            bce = nn.functional.binary_cross_entropy_with_logits(y[..., 2:], event[i], reduction='none')
            bce[:, 0, 2] = 0.
            loss = circular(error)+.25*circular(increment)+bce@tensor([.10, .20, .06])
            loss = (loss*weight[i]).sum()/weight[i].sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
    a, b, u, wi, wh, b1, b2, out, offset = (p.detach().numpy().astype(float) for p in params)
    net = dict(action=wi.T, memory=wh.T, bias=b1+b2, readout=out.T, offset=offset,
               sensor=a.T, sensor_bias=b, filter=u.T)
    return net, norm, dict(loss=history, seed=seed, windows=int(valid[:, 0].sum()),
                           extra=int(rare.any(1).sum()), extreme=int(rare.sum()),
                           severe=int((valid & events[..., 1]).sum()),
                           turns=int((valid & (abs(turns) > spin.TAIL)).sum()))


def calibrate(net, x, o, parent, truth, reverse, switch, tune, guide):
    raw = spin.latent(net, x, o['eye'], o['mask'])
    proposals, logits = spin.heads(raw)
    spread = proposals.std(0)
    change = np.radians(proposals.mean(0)/(1.+(spread/10.)**2))
    grid = np.linspace(0., 1., 9)

    def error(g, r, keep=None):
        shift = g*change+r*guide
        q = parent['quaternion']
        if keep is not None:
            return distance(spin.rotate(q[keep], shift[keep]), truth[keep])
        return distance(spin.rotate(q, shift), truth)

    # Pick two shared gains without fitting independent gains on small subsets.
    # Include a soft penalty on the angular excess above 30 degrees.
    keep = tune[:, 0]
    gains = [(g, r) for g in grid for r in grid]
    errors = np.stack([error(g, r, keep) for g, r in gains], -1)
    objective = errors+.25*(errors-spin.TAIL).clip(0.)
    means = np.stack([errors[tune[keep, k], k].mean(0) for k in range(4)])
    losses = np.stack([objective[tune[keep, k], k].mean(0) for k in range(4)])
    score = losses.mean(0)
    gain, restore = gains[score.argmin()]
    net.update(gain=np.array(gain), restore=np.array(restore))
    after = error(gain, restore)
    truth = np.stack((reverse, after > spin.TAIL, switch), -1)
    anchors = np.stack((parent['reverse_prob'], parent['prob'], parent['switch_prob']), -1)
    start = spin.logit(anchors)
    valid = np.broadcast_to(tune[..., None], truth.shape).copy()
    valid[:, 0, 2] = False

    def risk(g):
        log = start+g*(logits-start)
        intercept = np.zeros((4, 3))
        for _ in range(8):
            p = spin.sigmoid(log+intercept)
            curvature = (p*(1.-p)*valid).sum(0)+10.
            intercept -= (((p-truth)*valid).sum(0)+10.*intercept)/curvature
        lp = log+intercept
        return ((np.logaddexp(0., lp)-truth*lp)*valid).sum((0, 1))/valid.sum((0, 1)), intercept

    nll = np.stack([risk(g)[0] for g in grid])
    net['mix'] = grid[nll.argmin(0)]
    net['intercept'] = risk(net['mix'])[1]
    # Learn one shared disagreement correction for the extreme-event logit.
    X = spin.exposure(parent, spread, proposals.mean(0))
    net['risk_center'] = np.stack([X[tune[:, k], k].mean(0) for k in range(4)])
    X = (X-net['risk_center'])[tune]
    base = (start+net['mix']*(logits-start)+net['intercept'])[..., 1][tune]
    beta = np.zeros(4)
    for _ in range(8):
        prob = spin.sigmoid(base+X@beta)
        hess = (X.T*(prob*(1.-prob)))@X+8.*np.eye(4)
        beta -= np.linalg.solve(hess, X.T@(prob-truth[..., 1][tune])+8.*beta)
    net['risk'] = beta
    ratio = after/np.hypot(parent['radius'], gain*spread).clip(.1)
    net['width'] = np.array([.5+.5*np.quantile(ratio[tune[:, k], k], .90).clip(.75, 1.5)
                             for k in range(4)])
    return dict(gain=float(gain), restore=float(restore), risk=beta.tolist(), losses=losses.tolist(),
                mix=net['mix'].tolist(), grid=grid.tolist(),
                mean_deg=means.tolist(), logloss=nll.tolist())


def train(d, s, o, p, groups):
    x = spin.features(s, p)
    actual = d['actual'][:, :, 0, 3:]
    heading = spin.yaw(actual)
    target = np.degrees(spin.wrap(heading-spin.yaw(p['quaternion'])))
    turn = np.degrees(spin.wrap(np.diff(heading, axis=1, prepend=s['initial139'])))
    err = distance(p['quaternion'], actual)
    reverse = spin.reversed_spin(d['profile'])
    switch = between(d['profile'])
    labels = np.stack((reverse, err > spin.TAIL, switch), -1)
    runs = [fit(x, o, target, turn, labels, groups['fit'], SEED+j) for j in range(spin.MEMBERS)]
    net = {k: np.stack([m[k] for m, _, _ in runs]) for k in runs[0][0]}
    net.update({f'{k}_{name}': v for k, r in runs[0][1].items() for name, v in r.items()})
    for k in ('sensor_bias', 'bias'):
        net[k] = net[k][:, None, None]
    net['offset'] = net['offset'][:, None]
    calibration = calibrate(net, x, o, p, actual, reverse, switch, groups['tune'], spin.guide_change(s, p))
    z = spin.predict(net, s, o, parent=p)
    no_eye = spin.predict(net, s, dict(o, mask=np.zeros_like(o['mask'])), parent=p)
    ablated = distance(no_eye['quaternion'], actual)
    after = distance(z['quaternion'], actual)

    def summary(mask):
        def scores(e, v):
            r = e[mask]
            if not len(r):
                return dict(n=0)
            y = r > spin.TAIL
            return dict(n=len(r), mean_deg=float(r.mean()), below10=int((r < 10.).sum()),
                        severe=int(y.sum()), expected=float(v['prob'][mask].sum()),
                        brier=float(np.mean((v['prob'][mask]-y)**2)),
                        coverage=float(np.mean(r <= v['radius'][mask])),
                        reversal=int(reverse[mask].sum()),
                        reversal_brier=float(np.mean((v['reverse_prob'][mask]-reverse[mask])**2)))
        return dict(v155=scores(err, p), v159=scores(after, z), no_eye=scores(ablated, no_eye))

    scores = {name: [{key: summary(m & (np.arange(4) == k) & pick) for key, pick in
                      [('all', True), ('reversal', reverse), ('large_turn', abs(turn) > spin.TAIL),
                       ('v155_severe', err > spin.TAIL)]}
                     for k in range(4)] for name, m in groups.items()}
    return net, dict(parent=digest(spin.PARENT), archive=digest(DIR/'calibration.npz'),
                     training=[r[2] for r in runs], calibration=calibration, scores=scores)


def main(publish=False, dry=False):
    path, meta = DIR/'weights.npz', DIR/'fit.json'
    if publish and (dry or path.exists() or meta.exists()):
        raise FileExistsError(path)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, report = train(*records())
    print('Training', report['training'][0]['extra'], 'extreme windows')
    print('Gain, guide restoration and event mixing', net['gain'], net['restore'], net['mix'])
    for name, rows in report['scores'].items():
        if dry and name == 'check':
            continue
        print(name, [[[round(r['all'][v][k], 4) for v in ('v155', 'v159', 'no_eye')]
                      for k in ('mean_deg', 'reversal_brier', 'brier')] for r in rows])
    if publish:
        np.savez_compressed(path, **net, parent=report['parent'])
        save(meta, dict(**report, weights=digest(path)))
    elif not dry:
        existing = spin.load(path)
        for k, v in net.items():
            np.testing.assert_allclose(v, existing[k], atol=1.e-7, rtol=0.)
        compare(dict(**report, weights=digest(path)), read(meta), 'V159 learning')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish', action='store_true')
    cli.add_argument('--dry', action='store_true')
    main(**vars(cli.parse_args()))
