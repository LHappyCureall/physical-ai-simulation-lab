"""V81 diagnostic. Physically test the sampled travel envelope at a common restart."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from pose_lab.audit import read
from reach_lab import contact
from . import backward, robot

from drive_lab.sweep import K, CASES, SHOTS, trial, run as execute



def panel(state, origin, goal, layout, mu, mass, weights):
    """Compare longest predicted versus longest drift-screened motion before any replay."""
    delta,angles,axis,lever = backward.steering(state,goal)
    distance = np.linalg.norm(delta)
    if distance <= .010:
        return None
    direction = delta/distance
    geometry = contact.frame(state,layout)
    entry = backward.encounter(geometry,axis)
    drive = np.r_[np.repeat([.012,.025,.044,.070,.112],35),
                  np.clip(axis@delta+.005,.006,.116),np.clip(entry.min(-1)+.021,.006,.112)]
    a,l,e = np.tile(axis,(7,1)),np.tile(lever,7),np.tile(entry,(7,1))
    commands,mask = contact.rays(geometry,state[0,:2],np.tile(angles,7),l,drive,margin=.006)
    if mask.sum()<4 or np.unique(drive[mask]).size<2:
        return None
    progress,risk = backward.predict(weights,state,origin,a,l,drive,e,mu,mass)
    peak,_ = backward.drift(state,origin,a,progress,e)
    proj = progress*(a@direction)
    allowed = mask & (peak.max(1)<=backward.DRIFT) & (risk<=backward.RISK_LIMIT)
    raw = int(np.argmax(np.where(mask,proj,-np.inf)))
    guarded = int(np.argmax(np.where(allowed,proj,-np.inf))) if allowed.any() else None
    limit,_,n = backward.envelope(weights,state,goal,layout,mu,mass,origin)
    if n!=int(allowed.sum()) or abs(limit-(0. if guarded is None else proj[guarded]))>1.e-8:
        raise ValueError('Range panel disagrees with online selector')
    slots = [raw]
    def add(i):
        if i is not None and len(slots)<SHOTS and not any(np.allclose(
                commands[i],commands[j],rtol=0.,atol=1.e-8) for j in slots):
            slots.append(int(i))
    add(guarded)
    add(np.argmin(np.where(mask,risk,np.inf)))
    miss = np.linalg.norm(progress[:,None]*a-delta,axis=1)
    add(np.argmin(np.where(mask,miss,np.inf)))
    for i in np.flatnonzero(mask):
        if len(slots)==SHOTS:
            break
        add(i)
    if len(slots)!=SHOTS:
        return None
    selected = None if guarded is None else next(j for j,i in enumerate(slots)
             if np.allclose(commands[i],commands[guarded],rtol=0.,atol=1.e-8))
    return dict(indices=slots, guarded=selected, available=int(mask.sum()), admitted=n,
                direction=direction.tolist(), commands=commands[slots].tolist(),
                drive_mm=(drive[slots]*1000).tolist(), prediction_mm=(proj[slots]*1000).tolist(),
                peak_mm=(peak[slots].max(1)*1000).tolist(), risk=risk[slots].tolist(),
                allowed=allowed[slots].tolist())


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
            choice = panel(z['observed'][K], z['observed'][0], z['goal'], layout,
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


def run(args):
    execute(args, robot=robot, schedule=schedule)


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
            keep = spec['guarded']
            safe = [r['measured_mm'] for r in shots if not r['breach']]
            rows.append(dict(split=s, case=i, trials=shots, guarded=keep, max_mm=actual,
                             max_within_mm=max(safe, default=None), available=spec['available'],
                             admitted=spec['admitted'], predictions=spec['prediction_mm'],
                             risk=spec['risk'], allowed=spec['allowed'], drive=spec['drive_mm']))
    issued = [r for r in rows if r['guarded'] is not None]
    def metrics(items, guarded):
        pick = [r['guarded'] if guarded else 0 for r in items]
        selected = [r['trials'][j] for r,j in zip(items,pick)]
        clean = [x for x in selected if not x['breach']]
        return dict(tests=len(items), breaches=len(items)-len(clean),
                    mean_mm=float(np.mean([x['measured_mm'] for x in selected])) if selected else None,
                    compliant_mm=float(sum(x['measured_mm'] for x in clean)))
    summary = dict(starts=len(rows), tests=len(rows)*SHOTS, abstentions=len(rows)-len(issued),
                   changes=sum(r['guarded']!=0 for r in issued),
                   all_breached=sum(r['max_within_mm'] is None for r in rows),
                   abstained_with_option=sum(r['guarded'] is None and r['max_within_mm'] is not None for r in rows),
                   raw=metrics(rows,False), raw_matched=metrics(issued,False), constrained=metrics(issued,True),
                   breaches=sum(x['breach'] for r in rows for x in r['trials']))
    result = dict(summary=summary, cases=rows)
    if publish:
        save(dest, result)
    else:
        compare(result, read(dest), 'V81 physical travel comparison')
    print(summary)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=robot.ROOT)
    cli.add_argument('--publish', action='store_true')
    audit(**vars(cli.parse_args()))
