"""V130. Bounded advantage-weighted learning with two-action physical replay."""
from argparse import ArgumentParser

import numpy as np

from descent_lab import learn as prior
from guard_lab import early, early_train as critic
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import learn
from .learn_data import arrays, history, partition

TEMP_MM = 4.
BETA = .65
STEPS = 96
ROUNDS = 3


def group_probs(logits, starts, counts):
    high = np.maximum.reduceat(logits, starts)
    e = np.exp(logits-np.repeat(high, counts))
    return e/np.repeat(np.add.reduceat(e, starts), counts)


class Scores:
    def __init__(self, net, anchor, parent, x):
        p = early.forward(net, x)
        self.base = 32.*(p['breach']-.10)+.5*np.maximum(0., p['peak_mm']-14.)-7.*p['return_value']
        old, previous = [1000.*early.cost(early.forward(m, x)) for m in (anchor, parent)]
        ref = old + np.clip(previous-old, -prior.LIMIT_MM, prior.LIMIT_MM)
        self.low = np.maximum.reduce([np.full_like(ref, -16.), old-prior.LIMIT_MM,
                                      ref-learn.LIMIT_MM])
        self.high = np.minimum.reduce([np.full_like(ref, 16.), old+prior.LIMIT_MM,
                                       ref+learn.LIMIT_MM])
        self.x, self.ref = x-net['center'], ref

    def score(self, actor):
        a = np.tanh(self.x@actor)
        value = self.base-6.*a
        good = (self.low < value) & (value < self.high)
        return -np.clip(value, self.low, self.high)/TEMP_MM, (6./TEMP_MM)*(1.-a*a)*good

    def shift(self, actor):
        return float(abs(self.score(actor)[0]*TEMP_MM + self.ref).mean())


class Replay(Scores):
    """Two physically observed returns per state. Both alternatives are labeled."""
    def __init__(self, net, anchor, parent, pairs):
        if any(a.layout != b.layout or a.push != b.push or partition(a.layout[2]) != 'fit'
               or (a.arm, b.arm) != ('stay','swap') for a,b in pairs):
            raise ValueError('Mismatched physical pair')
        x, y, _, _ = arrays([r for pair in pairs for r in pair])
        super().__init__(net, anchor, parent, x)
        self.y = y[:, 2].reshape(-1, 2)
        self.counts = np.full(len(pairs), 2)
        self.starts = np.arange(0, len(x), 2)

    def loss(self, actor):
        logits, grad = self.score(actor)
        p = group_probs(logits, self.starts, self.counts).reshape(-1, 2)
        mean = (p*self.y).sum(1, keepdims=True)
        d = (p*(mean-self.y)).ravel()/len(self.y)
        return -float(mean.mean()), self.x.T@(d*grad)

    def initial(self):
        p = group_probs(-self.ref/TEMP_MM, self.starts, self.counts)
        return float((p.reshape(-1, 2)*self.y).sum(1).mean())


class Arrivals(Scores):
    """Reward only observed choices relative to the frozen parent's expected value."""
    def __init__(self, net, anchor, parent, decisions):
        if not decisions or any(partition(d.layout[2]) != 'fit' or
                                not 0 <= d.selected < len(d.x) for d in decisions):
            raise ValueError('Invalid decision history')
        x = np.vstack([d.x for d in decisions])
        super().__init__(net, anchor, parent, x)
        self.counts = np.array([len(d.x) for d in decisions])
        self.starts = np.cumsum(self.counts)-self.counts
        self.selected = self.starts+np.array([d.selected for d in decisions])
        self.prior = group_probs(-self.ref/TEMP_MM, self.starts, self.counts)
        q = early.forward(parent, x)['return_value']
        value = np.add.reduceat(self.prior*q, self.starts)
        self.advantage = np.array([d.reward for d in decisions])-value
        self.weights = np.exp(np.clip(self.advantage/BETA, -2., 2.))

    def loss(self, actor, ids):
        logits, grad = self.score(actor)
        p = group_probs(logits, self.starts, self.counts)
        weight = np.zeros(len(self.selected))
        weight[ids] = self.weights[ids]
        weight /= weight.sum()
        coeff = np.repeat(weight, self.counts)
        # Weighted log likelihood with a KL penalty from the frozen policy.
        obj = -weight@np.log(p[self.selected])+.35*((coeff*self.prior)@np.log(self.prior/p))
        d = coeff*(p+.35*(p-self.prior))
        d[self.selected] -= weight
        return float(obj), self.x.T@(d*grad)


def policy(parent, net, hold, pairs, decisions):
    anchor = early.load()['full']
    replay = Replay(net, anchor, parent, pairs)
    latest = Arrivals(net, anchor, parent, decisions)
    retention = Scores(net, anchor, parent, hold)
    rng = np.random.default_rng(130)
    actor = net['actor'].copy()
    seen = np.empty(0, int)
    rounds = []
    for batch in np.array_split(rng.permutation(len(decisions)), ROUNDS):
        past = -replay.loss(actor)[0]
        seen = np.r_[seen, batch]
        before = latest.loss(actor, seen)[0]
        trial = actor.copy()
        for step in range(STEPS):
            grad = latest.loss(trial, seen)[1]+.8*replay.loss(trial)[1]
            trial -= .05/(1.+.02*step)*(grad+.09*(trial-parent['actor']))
        checks = []
        for alpha in (1., .5, .25, .125, 0.):
            candidate = actor+alpha*(trial-actor)
            old = -replay.loss(candidate)[0]
            shift = retention.shift(candidate)
            score = latest.loss(candidate, seen)[0]
            checks.append(dict(alpha=alpha, paired_return=old, shift_mm=shift, loss=score))
            if (score <= before+1.e-7 and old >= past-.008 and
                    old >= replay.initial()-.012 and shift <= 1.) or alpha == 0.:
                actor = candidate
                break
        rounds.append(dict(seen=len(seen), arrivals=batch.tolist(), before=before,
                           checks=checks, alpha=alpha, rollback=alpha == 0.))
    summary = dict(steps=STEPS, rounds=rounds, pairs=len(pairs), measured_decisions=len(decisions),
                   alternatives=len(latest.ref), paired_before=replay.initial(),
                   paired_after=-replay.loss(actor)[0], beta=BETA, temperature_mm=TEMP_MM,
                   advantage_percentiles=np.percentile(latest.advantage, [5, 50, 95]).tolist(),
                   retention_shift_mm=retention.shift(actor))
    return dict(net, actor=actor), summary


def optimize(parent, rows, pairs, decisions):
    x, y, wave, split = arrays(rows)
    if np.any(split == 'test'):
        raise ValueError('Historical test actions cannot contribute to learning')
    old, recent, hold = wave < 5, wave == 5, split == 'retain'
    fit = split == 'fit'
    updated, trace = critic.fit_critic(parent, x, y, fit & old, fit & recent, 3)
    candidate, gate = critic.retain(parent, updated, x, y, dict(old=hold & old, combined=hold))
    net, actor = policy(parent, candidate, x[hold], pairs, decisions)
    retained = (not gate['rollback'] and not any(r['rollback'] for r in actor['rounds'])
                and actor['retention_shift_mm'] <= 1. and
                actor['paired_after'] >= actor['paired_before']-.012)
    if not retained:
        net = parent
    return net, dict(retained=bool(retained), critic=dict(**gate, **trace), policy=actor)


def train(rows, pairs, decisions, inputs, publish=False):
    dest = learn.DEST
    if publish and dest.exists():
        raise FileExistsError(dest)
    parent = prior.load()
    net, info = optimize(parent, [r for r in rows if partition(r.layout[2]) != 'test'], pairs, decisions)
    x, y, wave, split = arrays(rows)
    report = dict(**info, inputs=inputs,
                  counts={s:dict(total=int((split == s).sum()),
                                 recent=int(((split == s) & (wave == 5)).sum()))
                          for s in ('fit', 'retain', 'test')},
                  arrivals=[dict(layout=list(r.layout), push=r.push, reward=r.reward,
                                 choices=len(r.x)) for r in decisions],
                  hashes=dict(parent=digest(prior.MODEL), anchor=digest(early.MODEL),
                              history=digest(prior.DEST/'training.json')),
                  test={})
    for key, model in [('parent', parent), ('full', net)]:
        report['test'][key] = {s:critic.evaluate(model, x[mask], y[mask]) for s, mask in
                               [('all', split == 'test'), ('v128', (split == 'test') & (wave == 5))]}
    if publish:
        dest.mkdir(parents=True)
        np.savez(learn.MODEL, fields=early.FIELDS, outputs=early.OUTPUTS,
                 parent=digest(prior.MODEL), anchor=digest(early.MODEL),
                 limit_mm=learn.LIMIT_MM, **net)
    for k, value in learn.load()['full'].items():
        np.testing.assert_allclose(value, net[k], atol=1.e-8, rtol=0.)
    report['hashes']['weights'] = digest(learn.MODEL)
    if publish:
        save(dest/'training.json', report)
    else:
        compare(report, read(dest/'training.json'), 'V130 policy')
    print(report['counts'], report['retained'], report['critic']['alpha'])
    print([r['alpha'] for r in info['policy']['rounds']], report['hashes'])
    print(report['test'])
    return report


def run(publish=False):
    return train(*history(), publish=publish)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish', action='store_true')
    run(**vars(cli.parse_args()))
