"""Post-hoc local errors with measured starts. Separate from the frozen rollout scores."""
import argparse
import json
from pathlib import Path

import numpy as np
from .contacts import OFFSET
from .events import event_masks
from .protocol import HZ, LIMIT
from .rollout import error, rollout, weights
from .score import SPLIT_NAMES, validate


def diagnostics(root, name, model):
    s, a, f = validate(root/'data', name)
    hits = event_masks(s, a, f)['pair']
    w, t = np.where(hits)
    # Use the measured state once per marked tick to remove accumulated drift.
    before = s[w, t]
    one = rollout(before, a[w], f[w, t][:, None], model)[:, 1]
    dv = np.linalg.norm(one[..., 2:]-s[w, t+1, :, 2:], axis=-1).max(1)
    n = a.shape[1]
    i, j = np.triu_indices(n, 1)

    def proximity(worlds, p):
        r = a[worlds, :, 1]
        gap = np.linalg.norm(p[:, i]-p[:, j], axis=-1)-r[:, i]-r[:, j]
        walls = (LIMIT-r[..., None]-abs(p) < OFFSET).any(axis=(1, 2))
        return gap < OFFSET, walls

    near, walls = proximity(w, before[..., :2])
    incidence = np.eye(n, dtype=int)[i]+np.eye(n, dtype=int)[j]
    count = (near.astype(int) @ incidence).max(1)
    stats = {}
    for label, mask in [('isolated', (near.sum(1) == 1) & ~walls), ('shared', (count >= 2) & ~walls)]:
        x = dv[mask]
        stats[label] = dict(ticks=len(x), worlds=len(np.unique(w[mask])),
                            median_max_body_velocity_mm_s=float(np.median(x)*1000),
                            max_body_velocity_over_50_mm_s=int((x > .05).sum()))
    stats['all_pair_onsets'] = len(t)
    stats['mean_reference_speed_m_s'] = float(np.linalg.norm(s[..., 2:], axis=-1).mean())
    pred = rollout(s[:, 0], a, f, model)
    e = error(s, pred)
    k = int(e.mean(1).argmax())
    v = np.linalg.norm(pred[k, :, :, 2:]-s[k, :, :, 2:], axis=-1).max(-1)
    bad = np.flatnonzero(v > .05)
    worst = dict(world=f'{name}-{k:03d}', path_mm=float(e[k].mean()), at_1s_mm=float(e[k, HZ-1]))
    if len(bad):
        b = int(bad[0])
        nearby = proximity([k], s[k:k+1, b-1, :, :2])[0][0]
        worst.update(first_velocity_error_over_50_mm_s_at_state=b, elapsed_ms=b/HZ*1000,
                     before_pairs_1_based=np.column_stack((i[nearby]+1, j[nearby]+1)).tolist(),
                     position_mm=float(e[k, b-1]))
    return dict(onset_diagnostics=stats, worst_open_loop=worst)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    net = weights(args.root/'models/contact.npz')
    reports = {k: diagnostics(args.root, k, net) for k in SPLIT_NAMES}
    args.out.write_text(json.dumps(reports, indent=2, allow_nan=False)+'\n', encoding='utf8', newline='\n')
