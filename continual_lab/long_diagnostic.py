"""Secondary onset, recent-command and 120 Hz spin checks on C50BLIND."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from implicit_lab.predict import inputs
from object_lab.model import CENTER, WIDTH
from object_lab.score import save
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest, load
from refine_lab.long_score import repeated_bodies
from return_lab.long_rate import measured
from return_lab.long_train import SCALE, inertia, momentum
from sequence_lab.long_cache import SOURCE
from .long_blind import KEY, archive
from .long_events import TRAIN, clock, labels, measure, weak_contacts
from .long_score import SEEDS, forecast, models


def starts(h, gap):
    """Use one complete 100 ms quiet period to separate events at either rate."""
    if h.ndim != 3 or h.dtype != bool or gap not in (6, 12) or h.shape[1] % gap:
        raise ValueError('Expected whole 100 ms bins of body contact flags')
    history = np.pad(h.astype(int), ((0, 0), (gap+1, 0), (0, 0))).cumsum(1)
    recent = history[:, gap:-1]-history[:, :-(gap+1)]
    return (h & (recent == 0)).reshape(len(h), -1, gap, h.shape[-1]).any(2)


def onsets(pair):
    """At least twelve quiet physics ticks separate distinct body-contact onsets."""
    return starts((pair > .001).any(-1), 12)


def command_key(force, hz):
    """Condition the clock on whether the body received a pulse in the last cycle."""
    if hz not in (60, 120) or force.shape[1] % (hz//10):
        raise ValueError('Expected complete command bins')
    hit = (force != 0.).any(-1).reshape(len(force), -1, hz//10, force.shape[2]).any(2)
    cumulative = np.pad(hit.astype(int), ((0, 0), (9, 0), (0, 0))).cumsum(1)
    active = cumulative[:, 9:]-cumulative[:, :-9] > 0
    return clock(hit.shape[1])[None, :, None]+19*active


def fit_command():
    train = load(SOURCE, TRAIN[0])
    x = command_key(train['force'], 60)
    y = weak_contacts(train['pair'], train['state']).numpy().reshape(len(x), -1, x.shape[1])
    hits = np.bincount(x.ravel(), y.transpose(0, 2, 1).ravel(), minlength=38)
    totals = np.bincount(x.ravel(), minlength=38)
    return (hits+1.)/(totals+2.)


@torch.no_grad()
def audit(root, publish=False):
    torch.set_num_threads(1)
    dest = root/'diagnostic.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    command = fit_command()
    heads, _ = archive(root)
    initial, force, _, _, z = inputs(root, KEY)
    scores = read(root/'scores.json')
    nets = models(root)
    with np.load(root/f'data/{KEY}.npz', allow_pickle=False) as data:
        ids = data['ids']
        tensor = inertia(ids, z)
        predictions = forecast(heads, initial, force, z, tensor, nets, scores['event_baselines']['frequency'])
        # Recorded states and actual mass enter only the independent reference.
        raw = np.zeros_like(z, dtype='d')
        raw[..., 0] = (data['props'][..., 0].astype('d')-CENTER[0])/WIDTH[0]
        logged = measured(data['state'].astype('d'), inertia(ids, raw))
        pair = data['pair']
    current = labels(pair)
    started = onsets(pair)
    if not np.all(~started | current):
        raise ValueError('Onset without a contact')
    probability = np.mean([predictions[s]['probability'] for s in SEEDS], 0)
    baselines = dict(command=command[command_key(force, 120)], event=probability)
    events = {}
    for tag, mask in [('contact', current), ('onset', started)]:
        for suffix, start in [('', 0), ('_after_one', 10)]:
            y = mask[:, start:]
            stats = {k: measure(y, values[:, start:]) for k, values in baselines.items()}
            means = {k: {m: float(np.mean(v)) for m, v in row.items()} for k, row in stats.items()}
            events[tag+suffix] = dict(positive=int(y.sum()), total=int(y.size), means=means)
    compare(events['contact']['means']['event'], scores['cohorts'][KEY]['contacts']['all']['means']['event'],
            'V50 event predictions')
    repeat = repeated_bodies(pair)[:, 1:]
    velocity = {}
    for method in ('after_one', 'v48', 'event', 'unsupervised_gate'):
        errors = [(momentum(predictions[s][method].double(), tensor)-logged).norm(dim=-1)/SCALE for s in SEEDS]
        diff = torch.stack(errors).mean(0).numpy().reshape(len(ids), ids.shape[1], -1).transpose(0, 2, 1)
        velocity[method] = dict(all_mNms=float(diff.mean()),
                                repeat_mNms=float(((diff*repeat).sum((1, 2))/repeat.sum((1, 2))).mean()))
    result = dict(exploratory=True, scores=_digest(root/'scores.json'), command_rates=command.tolist(),
                  event_checks=events, logged_velocity=velocity)
    print(events, velocity)
    if publish:
        save(dest, result)
    else:
        compare(result, read(dest), 'V50 secondary checks')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    audit(args.root, args.publish)
