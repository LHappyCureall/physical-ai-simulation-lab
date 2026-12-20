"""Last V50 test. Score the frozen onset networks on an independent 84 s capture."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from implicit_lab.predict import inputs
from object_lab.protocol import SPLITS, TEST
from object_lab.score import save
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest
from sequence_lab.long_cache import REFERENCE
from .long_blind import CONFIRM, archive
from .long_diagnostic import onsets
from .long_events import measure
from .long_onset import features, predict, summary
from .long_score import verify_splits

FROZEN = REFERENCE/'continual/long'
WEIGHTS = 'e568a6a50161efdd8dcb3d9fc5f1a2fb6150b42c5a14aa00dc7f12b795205afa'
RECORD = '13f7e6988d365dfdc6339bb8a02a260fce5079c28ebcaf51a311e7dd12f904f3'


def locked():
    verify_splits()
    if SPLITS[CONFIRM] != (8, 8, 84, 50508) or [k for k, d in SPLITS.items() if d[-1] == 50508] != [CONFIRM]:
        raise ValueError('Expected eight fresh confirmation worlds')
    compare(_digest(FROZEN/'onset.json'), RECORD, 'frozen onset protocol')
    compare(_digest(FROZEN/'onset.npz'), WEIGHTS, 'frozen onset weights')
    record = read(FROZEN/'onset.json')
    compare(record['sha256'], WEIGHTS, 'frozen model identity')
    compare(_digest(FROZEN/'scores.json'), record['scores'], 'original cohorts')
    if CONFIRM in record['cohorts']:
        raise ValueError('Already evaluated in exploratory follow-up')
    with np.load(FROZEN/'onset.npz', allow_pickle=False) as models:
        return {k: models[k] for k in models.files}, record['training']


@torch.no_grad()
def check(root, publish=False):
    torch.set_num_threads(1)
    dest = root/'onset.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    models, train = locked()
    heads, expert = archive(root, key=CONFIRM)
    state, command, _, _, z = inputs(root, CONFIRM)
    x, table = features(state, command, z, heads, 120)
    forecasts = predict(x, models)
    forecasts['clock_recent'] = np.asarray(train['rate'])[table]
    forecasts['constant'] = np.full(table.shape, train['frequency'])
    file = root/f'data/{CONFIRM}.npz'
    with np.load(file, allow_pickle=False) as data:
        if not np.all(data['ids'] == np.asarray(TEST)):
            raise ValueError('Unexpected shape family')
        labels = onsets(data['pair'])
    rows = {}
    for name, first in (('all', 0), ('after_one', 10)):
        y = labels[:, first:]
        rows[name] = dict(positive=int(y.sum()), size=y.size, per_world={
            method: measure(y, p[:, first:]) for method, p in forecasts.items()})
    result = dict(split=CONFIRM, seed=50508, source=_digest(file), physics=expert,
                  frozen_record=RECORD, weights=WEIGHTS, summary=summary([rows]), cohorts=rows)
    print(result['summary'], flush=True)
    if publish:
        save(dest, result)
    else:
        compare(result, read(dest), 'frozen onset confirmation')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    check(args.root, args.publish)
