"""Post-hoc test of increasing only the deployed Newton budget on eight bodies."""
import numpy as np
from object_lab.model import free_sensor, identify
from object_lab.check import validate
from object_lab.diagnostics import paired
from pose_lab.score import window
from unified_lab.shapes import catalog, offsets
from .model import load, forecast


def evaluate(root):
    from .score import impacts, summarize
    key = 's21eight'
    meta = validate(root/'data', key)
    w = load(root/'model/weights.npz')
    with np.load(root/'data'/f'{key}.npz') as z:
        s, f, pair = z['state0'], z['force'], z['pair']
        truth = z['state'][:, 12::12, :, :7]
        layout = [offsets(catalog()[i]) for i in z['ids'][0]]
        props = identify(free_sensor(z['probe_state'], z['probe_force']), w, len(layout))
    first, second, events = window(pair), window(pair, True), impacts(pair)
    rows = {}
    for steps in (2, 8):
        chunks, residuals = [], []
        loaded_pairs, bins = 0, 0
        for i in range(0,len(s),2):
            idx = slice(i,i+2)
            pred, extra = forecast(s[idx], f[idx], layout, w, props[idx], newton=steps, stats=True)
            chunks.append(pred)
            diag = extra['stats']
            residuals.append(diag['residual'].ravel())
            pairs = np.triu(diag['normal_impulse'], 1) > 1.e-7
            loaded_pairs += int(pairs.any((-1,-2)).sum())
            bins += int(pairs.any((-1,-2)).size)
        row = summarize(np.concatenate(chunks), truth, layout, first, second, events, False)
        row.update(mean_native_residual_Ns=float(np.concatenate(residuals).mean()),
                   world_bins=bins, bins_with_pair_load=loaded_pairs)
        rows[str(steps)] = row
    diff = {k:paired(rows['2'][k]['per_world'], rows['8'][k]['per_world'])
            for k in ('angle_deg','xyz_mm')}
    return dict(capture=meta, methods=rows, gain=diff)
