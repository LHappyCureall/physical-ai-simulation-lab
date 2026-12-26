"""V77 diagnostic. Physically test the sampled travel envelope at a common restart."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from pose_lab.audit import read
from reach_lab import contact
from . import backward, robot

K = 3
CASES = 3
SHOTS = 4


def panel(state, goal, layout, mu, mass, weights):
    """Pick four attainable commands using the archived scan and pre-push estimates only."""
    delta, angles, axis, lever = backward.steering(state, goal)
    distance = np.linalg.norm(delta)
    if distance <= .010:
        return None
    direction = delta/distance
    drives = np.repeat([.014, .032, .063, .112], 35)
    lever = np.tile(lever, 4)
    axis = np.tile(axis, (4, 1))
    cmd, ok = contact.rays(contact.frame(state, layout), state[0, :2], np.tile(angles, 4), lever, drives)
    if len(np.unique(drives[ok])) < 2 or ok.sum() < SHOTS:
        return None
    nominal = drives*(axis@direction)
    prediction = backward.predict(weights, state, axis, lever, drives, mu, mass)*(axis@direction)
    best = int(np.argmax(np.where(ok, prediction, -np.inf)))
    raw = int(np.argmax(np.where(ok, nominal, -np.inf)))
    indices = list(dict.fromkeys((best, raw)))
    # Include other stroke lengths first, then fill any remaining slots by predicted reach.
    order = np.argsort(-prediction, kind='stable')
    for j in order:
        if len(indices) == SHOTS:
            break
        if ok[j] and j not in indices and drives[j] not in drives[indices]:
            indices.append(int(j))
    for j in order:
        if len(indices) == SHOTS:
            break
        if ok[j] and j not in indices:
            indices.append(int(j))
    limit, _ = backward.capacity(weights, state, goal, layout, mu, mass)
    np.testing.assert_allclose(limit, prediction[best], rtol=0., atol=1.e-10)
    return dict(indices=indices, nominal_pick=indices.index(raw), available=int(ok.sum()),
                direction=direction.tolist(), commands=cmd[indices].tolist(),
                drive_mm=(drives[indices]*1000).tolist(), nominal_mm=(nominal[indices]*1000).tolist(),
                prediction_mm=(prediction[indices]*1000).tolist())


def schedule(root, split):
    folder = root/'paired'/split
    scan = folder/'scan.npz'
    if digest(scan) != read(folder/'manifest.json')['scan_sha256']:
        raise ValueError('Source scan hash mismatch')
    with np.load(scan, allow_pickle=False) as z:
        layout = [z[f'cells_{j}'] for j in range(3)]
    weights = backward.load()
    rows = []
    for i in range(robot.BLOCKS['paired'][1]):
        stem = folder/f'full-{i:03d}'
        plans = read(stem.with_suffix('.json'))['plans']
        if len(plans) <= K or 'estimated_mass' not in plans[K]:
            continue
        p = plans[K]
        with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
            choice = panel(z['observed'][K], z['goal'], layout,
                           p['estimated_friction'], p['estimated_mass'], weights)
        if choice is None:
            continue
        # Rotate shot order across the twelve states.
        shift = len(rows)+robot.FAMILIES.index(split)
        rows.append(dict(case=i, order=np.roll(np.arange(SHOTS), -shift).tolist(),
                         hashes={e:digest(stem.with_suffix('.'+e)) for e in ('json', 'npz')}, **choice))
        if len(rows) == CASES:
            break
    if len(rows) != CASES:
        raise ValueError('Not enough eligible decision states')
    return dict(split=split, at=K, rows=rows, model=digest(robot.DRIVE), source_scan=digest(scan))


def run(args, *, robot=robot, schedule=schedule):
    import os
    from budget_lab.branch_arm import restore
    from object_lab.arm import PropertyBench
    from pose_lab.arm import _save as save
    from pose_lab.geometry import FLOOR, HEIGHT
    if (args.studio or args.count is not None or args.renders != 6
            or digest(args.model) != digest(robot.DRIVE)):
        raise ValueError('Require six renders and frozen travel weights')
    root = args.out.parent.parent
    s = args.split
    design = schedule(root, s)
    save(args.out/'schedule.json', design)
    layouts = robot.protocol('paired')[2](s)
    scan = np.zeros((3, 7))
    scan[:, 0] = [.385, .52, .655]
    scan[:, 2] = FLOOR+HEIGHT/2+.0001
    scan[:, 6] = 1.
    b = PropertyBench(args.out, 6, scan, robot.arm_layout(s), layouts[0][2], False)
    sha = b.calibrate(scan)
    records = []
    for spec in design['rows']:
        i = spec['case']
        start, goal, props = layouts[i]
        with np.load(root/'paired'/s/f'full-{i:03d}.npz', allow_pickle=False) as source:
            z = dict(source)
        for j in spec['order']:
            properties = b.configure(start, goal, props)
            at = spec.get('at', K)
            trace, velocity = restore(b, z, at)
            trace.stroke(spec['commands'][j])
            trace.measure()
            # Keep the new physical suffix. The unmodified prefix is already archived.
            f = trace.frames
            t = int(z['ticks'][at])
            data = {k:np.asarray(f[k][t:]) for k in ('state', 'q', 'tcp', 'paddle', 'contact', 'phase')}
            for k in ('rgb', 'depth', 'observed'):
                data[k] = np.asarray(f[k][-2:])
            name = spec.get('tag', f'trial-{i:03d}')+f'-{j}.npz'
            np.savez_compressed(args.out/name, **data, cmd=f['actions'][-1], velocity=velocity)
            records.append(dict(file=name, sha256=digest(args.out/name), properties=properties))
            print(f'[Travel] {s} {name}', flush=True)
    save(args.out/'manifest.json', dict(split=s, hz=240, scan_sha256=sha, records=records,
         base_mass_kg=b.nominal_mass.ravel()[b.order_bodies].tolist(),
         base_inertia_kg_m2=b.nominal_inertia[b.order_bodies].tolist(),
         isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip()))


def trial(data, archive, spec, j):
    from budget_lab.branch_score import delta
    cmd = spec['commands'][j]
    np.testing.assert_array_equal(data['cmd'], cmd)
    t = int(archive['ticks'][spec.get('at', K)])
    state = data['state']
    steps = sum(round(sec*240)+24 for sec in (.55, .30, .7))+round((cmd[4]+.16)*240)+48
    if (state.shape != (steps+1, 3, 13) or data['paddle'].shape != (steps, 3)
            or len(data['phase']) != steps or data['q'].shape != (steps+1, 9)
            or data['tcp'].shape != (steps+1, 3) or data['contact'].shape != (steps, 3, 3)
            or not all(np.isfinite(data[k]).all() for k in ('state', 'paddle', 'q', 'tcp', 'contact'))):
        raise ValueError('Invalid travel test frames')
    np.testing.assert_allclose(data['q'][0], archive['q'][t], rtol=0., atol=2.e-6)
    np.testing.assert_allclose(data['tcp'][0], archive['tcp'][t], rtol=0., atol=.00015)
    np.testing.assert_allclose(data['velocity'], 240.*(archive['q'][t]-archive['q'][t-1]), atol=1.e-5)
    np.testing.assert_allclose(state[0, :, 7:], archive['state'][t, :, 7:], rtol=0., atol=1.e-5)
    reset = delta(archive['state'][t, :, :7], state[0, :, :7])
    if reset['mm'] > .002 or reset['degrees'] > .001:
        raise ValueError('Restored body pose moved')
    shift = (state[-1, 0, :2].astype(float)-state[0, 0, :2])*1000
    progress = float(shift@spec['direction'])
    prefix = archive['state'][:t]
    path = np.concatenate((prefix, state))[:, 1:, :2].astype(float)
    peak = np.linalg.norm(path-path[0], axis=2).max()*1000
    return dict(measured_mm=progress, peak_mm=float(peak), breach=bool(peak > 20.),
                impulse_Ns=float(data['paddle'][:, 0].sum()), reset=reset)


def audit(root, publish=False):
    from object_lab.arm_score import _physical_readback
    from object_lab.score import save
    from pose_lab.audit import compare
    from unified_lab.arm_score import _scan
    dest = root/'sweep/results.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    rows = []
    for s in robot.FAMILIES:
        src = root/'paired'/s
        folder = root/'sweep'/s
        if (folder/'complete.txt').read_text().strip() != 'OK':
            raise ValueError('Incomplete diagnostic')
        design = schedule(root, s)
        recorded = read(folder/'schedule.json')
        compare(design, recorded, 'Travel test panel')
        for saved, computed in zip(recorded['rows'], design['rows'], strict=True):
            np.testing.assert_allclose(saved['commands'], computed['commands'], rtol=0., atol=1.e-12)
        meta = read(folder/'manifest.json')
        if meta['hz'] != 240 or meta['split'] != s or len(meta['records']) != CASES*SHOTS:
            raise ValueError('Incorrect suite')
        _scan(folder/'scan.npz', meta['scan_sha256'])
        _scan(src/'scan.npz', design['source_scan'])
        layouts = robot.protocol('paired')[2](s)
        records = iter(meta['records'])
        for spec in recorded['rows']:
            i = spec['case']
            shots = [None]*SHOTS
            with np.load(src/f'full-{i:03d}.npz', allow_pickle=False) as z:
                archive = {k:z[k] for k in ('ticks', 'state', 'q', 'tcp')}
            for j in spec['order']:
                mark = next(records)
                name = f'trial-{i:03d}-{j}.npz'
                if mark['file'] != name or mark['sha256'] != digest(folder/name):
                    raise ValueError('Incorrect sweep record')
                _physical_readback(meta, mark['properties'], layouts[i][2])
                with np.load(folder/name, allow_pickle=False) as data:
                    shots[j] = trial(data, archive, spec, j)
            measured = np.array([x['measured_mm'] for x in shots])
            actual = float(measured.max())
            raw = spec['nominal_pick']
            within = [x['measured_mm'] for x in shots if not x['breach']]
            rows.append(dict(split=s, case=i, trials=shots, max_mm=actual,
                             max_within_mm=max(within, default=None), nominal_breach=shots[raw]['breach'],
                             prediction_mm=spec['prediction_mm'][0], nominal_mm=spec['nominal_mm'][raw],
                             learned_gap_mm=actual-float(measured[0]),
                             nominal_gap_mm=actual-float(measured[raw]), changed=raw != 0))
    def mean(key):
        return float(np.mean([r[key] for r in rows]))
    def mae(key):
        return float(np.mean([abs(r[key]-r['max_mm']) for r in rows]))
    summary = dict(starts=len(rows), tests=len(rows)*SHOTS, changes=sum(r['changed'] for r in rows),
                   max_mae_mm=mae('prediction_mm'), nominal_mae_mm=mae('nominal_mm'),
                   learned_gap_mm=mean('learned_gap_mm'), nominal_gap_mm=mean('nominal_gap_mm'),
                   best=sum(r['learned_gap_mm'] == 0. for r in rows),
                   nominal_best=sum(r['nominal_gap_mm'] == 0. for r in rows),
                   breaches=sum(x['breach'] for r in rows for x in r['trials']),
                   nominal_breaches=sum(r['nominal_breach'] for r in rows),
                   all_breached=sum(r['max_within_mm'] is None for r in rows),
                   max_within=sum(r['max_within_mm'] == r['max_mm'] for r in rows),
                   learned_breaches=sum(r['trials'][0]['breach'] for r in rows))
    result = dict(summary=summary, cases=rows)
    if publish:
        save(dest, result)
    else:
        compare(result, read(dest), 'V77 physical travel comparison')
    print(summary)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=robot.ROOT)
    cli.add_argument('--publish', action='store_true')
    audit(**vars(cli.parse_args()))
