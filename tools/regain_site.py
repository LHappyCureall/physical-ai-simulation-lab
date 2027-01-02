"""Export the V173–176 interactive study from the frozen, scored Isaac Sim recordings."""
from argparse import ArgumentParser
import json
from pathlib import Path

from object_lab.observations import digest
from pose_lab.audit import read
from regain_lab import robot
from tools.carry_site import branches, impact, mm, movement


DEST = robot.ROOT.parents[1]/'web/regain-data.js'


def identity(row):
    return row['split'], row['case']


def decisions(log, effects):
    """Keep a rejected proposal separate from a newly inserted and executed command."""
    rows = []
    for k, (plan, effect) in enumerate(zip(log['plans'][1:], effects, strict=True), 1):
        info = plan['regain']
        issued = log['actions'][k] if k < len(log['actions']) else None
        if effect['push'] != k+1 or (plan['commands'][0] if plan['commands'] else None) != issued:
            raise ValueError('Recovery decision and arm disagree')
        offers = []
        for source, options in [('topup', info['topup']['commands']), ('side', info['side'])]:
            inserted = [cmd for cmd in options if cmd in info['added']]
            tally = dict(generated=len(options), screened=len(inserted), executed=issued in inserted)
            if tally != effect[source]:
                raise ValueError('Changed recovery attribution')
            for cmd in options:
                offers.append(dict(source=source, xy=mm(cmd[:4]), inserted=cmd in inserted,
                                   matched=cmd == issued))
        rows.append(dict(**effect, offers=offers, issued=mm(issued[:4]) if issued else None))
    return rows


def subject(root, case, effect):
    split, i = identity(case)
    folder = root/'paired'/split
    if len({case[k]['probe'] for k in robot.TRIO}) != 1:
        raise ValueError('Mismatched probes')
    result = dict(split=split, case=i, **{k:movement(folder, i, k, case[k]) for k in robot.TRIO})
    log = read(folder/f'full-{i:03d}.json')
    result['decisions'] = decisions(log, effect['recoveries'])
    for k, action in enumerate(result['full']['actions']):
        if not action['risk']:
            continue
        review = log['plans'][k]['descent128']
        row = review['rows'][review['selected']]
        branch = row['rl']['branch']
        side = row.get('side174')
        assessed = row['rl']['target'] and branch['reason'] not in ('outside','blocked')
        action['risk'].update(
            threshold=row['trigger_threshold'], steps=row['forecast_steps'],
            rotation_mm=1000.*row['world175_m'], side_mm=side['error_mm'] if side else None,
            model=branch['source'], contact=branch['contact_risk'] if assessed else None,
            brake={e['tick']:[e['retimed'], e['stop_latched'], e['stop_body'], e['stop_peak_mm']]
                   for e in log['events'][k]},
            runout={e['tick']:e['runout173'] for e in log['events'][k] if e['runout173']})
    return result


def validate(root, cases, effects, films, release):
    for name, sha in release['inputs'].items():
        if digest(root/name) != sha:
            raise ValueError('Changed release input '+name)
    if digest(root/'scores/paired.json') != effects['source']:
        raise ValueError('Mismatched effects panel')
    expected = [(s, i) for s in robot.FAMILIES for i in range(robot.BLOCKS['paired'][1])]
    if list(map(identity, cases)) != expected or list(map(identity, effects['rows'])) != expected:
        raise ValueError('Incomplete or reordered trial panel')
    files = read(root/'scores/sources.json')
    for split, case in expected:
        for mode in robot.TRIO:
            for ext in ('json','npz'):
                name = f'paired/{split}/{mode}-{case:03d}.{ext}'
                if digest(root/name) != files[name]:
                    raise ValueError('Changed trial '+name)
    index = {identity(r):r for r in cases}
    if set(films) != {'topup','side','gain','loss','studio'}:
        raise ValueError('Incomplete film index')
    for key, film in films.items():
        for ext in ('mp4', 'png'):
            if digest(root/f'film-{key}.{ext}') != film[ext+'_sha256']:
                raise ValueError('Changed film '+key)
        if key != 'studio':
            row = index[identity(film)]
            if any(film[m]['success'] != row[m]['success'] for m in robot.TRIO):
                raise ValueError('Incorrect film outcome')
            for m, checks in zip(('v172','full'),film['source_sha256'],strict=True):
                for ext in ('npz','json'):
                    name = f"paired/{row['split']}/{m}-{row['case']:03d}.{ext}"
                    if checks[ext] != files[name]:
                        raise ValueError('Film does not use the scored recording')


def build(root):
    scores = root/'scores'
    cases = read(scores/'paired.json')['cases']
    effects = read(scores/'effects.json')
    release = read(root/'promotion.json')
    films = read(root/'film-index.json')['films']
    validate(root, cases, effects, films, release)
    report = read(root/'uncertainty.json')
    forecasts = read(root/'rollout.json')['paired']['full']['reference']['all']
    rotation = [dict(n=forecasts[str(i)]['windows'], **forecasts[str(i)].get('rotation_deg',{}))
                for i in range(1,5)]
    history = read(root/'returns/fit.json')
    training = {str(p):dict(enabled=r['enabled'], retained=r['retained_round'],
                            holdout=r['partitions']['holdout'])
                for p, r in history['stage_models'].items()}
    training['3'] = dict(retained=history['retained_round'], holdout=history['partitions']['holdout'],
                         active=history['calibration_active'])
    flights = read(scores/'runout.json')['live']
    trials = [subject(root, r, e) for r, e in zip(cases, effects['rows'], strict=True)]
    for kind in ('topup','side'):
        for field, value in effects['summary'][kind].items():
            if sum(d[kind][field] for trial in trials for d in trial['decisions']) != value:
                raise ValueError('Inconsistent recovery totals')
    if sum(bool(a['risk'] and a['risk']['runout']) for c in trials
           for a in c['full']['actions']) != flights['strokes']:
        raise ValueError('Brake and runout records disagree')
    return dict(scenes={s:[mm(shape) for shape in robot.arm_layout(s)] for s in robot.FAMILIES},
                summary=read(scores/'summary.json'), release=release, films=films, cases=trials,
                effects=effects['summary'], comparisons=effects['comparisons'], runout=flights,
                impact=impact(root), training=training, forks=list(branches(root)),
                routes=read(scores/'routes.json'), gate=read(root/'eligibility.json')['eligibility'],
                rotation=rotation, components=[row['all'] for row in report['components']],
                adaptive=report['adaptive'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    data = 'window.REGAIN176='+json.dumps(build(robot.ROOT),separators=(',',':'),allow_nan=False)+';\n'
    if args.publish:
        with DEST.open('x',encoding='utf8',newline='\n') as stream:
            stream.write(data)
    elif DEST.read_text(encoding='utf8') != data:
        raise ValueError('Outdated V176 interactive data')
    print('Verified V176 explorer',len(data),'characters')
