"""V128 uncertainty in SO(3), rare-event probabilities and conditional mixture ablations."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from lateral_lab.spin_audit import measure
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import BOOTSTRAP,SEED
from pose_lab.audit import read,compare
from refine_lab.score import sources
from refine_lab.score_metrics import indices
from tandem_lab.spin_audit import compare_risk
from vector_lab.spin_audit import refresh

from . import robot,spin,spin_fit,spin_timing
from .score_protocol import (DESIGN,TEST,compare_live,reference_uncertainty,
                             uncertainty,verify_cases)


def controls():
    """Constant radius and frequency benchmarks from pre-test records."""
    s,o,_,groups = spin_fit.records()
    fit,calib = groups['fit'],groups['calibration']
    y = spin_fit.distance(spin.predict(spin.load(),s,o)['quaternion'],s['actual'])
    fixed = spin_fit.calibration({k:s[k][calib] for k in ('layout','horizon')},y[calib])
    return [dict(rate=float((y[fit[:,j],j]>spin.TAIL).mean()),radius_deg=q['quantile'],layouts=q['layouts'])
            for j,q in enumerate(fixed)]


def horizon(cases,h):
    return [dict(index=i,split=c['split'],case=c['case'],push=w['push'],
                 repeated=step['contact_strokes']>=2,
                 prior=step['rotation_reference_deg'],error=step['rotation_after_deg'],
                 radius=step['radius_deg'],p=step['tail_prob'],
                 prior_radius=step['radius_reference_deg'],prior_p=step['tail_reference_prob'])
            for i,c in enumerate(cases) for w in c['windows']
            for step in w['steps'] if step['horizon']==h]


def panel(source,study,mode,baseline):
    cases = source['cases']
    compare(uncertainty(cases),source['uncertainty'],'Uncertainty')
    compare(reference_uncertainty(cases),source['uncertainty_reference'],'Reference uncertainty')
    n = compare_live(study,mode,cases)
    if n!=source['online_estimates']:
        raise ValueError('Winner count changed')
    draws = indices(cases)
    report = dict(verification=dict(issued=n),all=[],repeat=[])
    for h,old in enumerate(baseline,1):
        rows = horizon(cases,h)
        info = measure(rows,old,draws)
        archived = source['reference']['all'][str(h)]
        if info['windows']!=archived['windows']:
            raise ValueError('Window count changed')
        if rows:
            ref = archived['rotation_deg']
            np.testing.assert_allclose([info['current']['mean'],info['earlier']['mean']],
                                       [ref['after'],ref['before']],atol=1.e-8,rtol=0.)
            np.testing.assert_allclose(info['improvement']['ci95'],ref['ci95'],atol=1.e-8,rtol=0.)
            compared = compare_risk(rows,draws)
            prior = compared.pop('v95')
            prior['brier_on_v127'] = prior.pop('brier_on_v98')
            compared.update(v123=prior,v127_bins=compared.pop('v98_bins'))
            info['comparison'] = compared
        report['all'].append(info)
        report['repeat'].append(measure([r for r in rows if r['repeated']],old,draws))
    return report


def verify_mixtures(study,timing):
    """Recheck every actually issued post-probe V128 approach, including replacements."""
    count = 0
    for item,trial in zip(study['cases'],timing['rows'],strict=True):
        if (item['split'],item['case'])!=(trial['split'],trial['case']):
            raise ValueError('Mismatched V128 approach roster')
        actual = item['full']
        chosen = [s for s in actual['searches'] if s['queue_length']]
        for decision,record in zip(chosen,trial['steps'],strict=True):
            action = decision['descent128']
            if action['selected']!=decision['selected_index'] or record['push']!=decision['stroke']+1:
                raise ValueError('Wrong selected approach')
            online = action['rows'][action['selected']]
            for key in ('mass','turns_deg','spread_deg','tilt','tilt_prob','prob','radius'):
                np.testing.assert_allclose(record[key],online[key],atol=1.e-6,rtol=0.)
            np.testing.assert_allclose(actual['strokes'][decision['stroke']]['tilt_deg'],
                                       record['tilt_measured'],atol=1.e-6,rtol=0.)
            count += 1
    return count


def score(root):
    rollout = read(root/'rollout.json')
    archive = read(root/'scores/sources.json')
    compare(sources(root),archive,'Archived trajectories')
    if rollout['weights']!=digest(robot.WORLD) or rollout['v123']!=digest(robot.FROZEN):
        raise ValueError('Wrong V127 checkpoint or parent')
    training = read(spin.DIR/'fit.json')
    if (training['weights']!=rollout['weights'] or training['parent']!=rollout['v123']
            or training['archive']!=digest(spin.DIR/'calibration.npz')):
        raise ValueError('Model or training archives changed')
    baseline = controls()
    result = dict(bootstrap=BOOTSTRAP,seed=SEED,controls=baseline,
                  files={f:digest(root/f) for f in ['rollout.json','scores/sources.json']},
                  training=digest(spin.DIR/'fit.json'))
    for block in TEST:
        study = read(root/'scores'/f'{block}.json')
        verify_cases(study,block)
        result[block] = {}
        for mode in DESIGN[block][2]:
            source = rollout[block][mode]
            report = panel(source,study,mode,baseline)
            result[block][mode] = report
            if (block,mode)==('paired','full'):
                cases = source['cases']
                draws = indices(cases)
                result['four_steps'] = horizon(cases,4)
                result['timing'] = spin_timing.audit(root,cases,draws)
                result['refresh'] = refresh(cases,draws)
                checked = verify_mixtures(study,result['timing'])
                if checked!=report['verification']['issued']:
                    raise ValueError('Missing mixture risk forecast')
                report['verification']['mixtures'] = checked
                for m,r in zip(result['timing']['all'],report['all'],strict=True):
                    if m['windows']!=r['windows']:
                        raise ValueError('Missing angular observations')
    compare(sources(root),archive,'Recordings after audit')
    return result


def main(root=robot.ROOT,publish=False,figure=None,refresh_figure=None,mixture_figure=None):
    target = root/'uncertainty.json'
    if publish and target.exists():
        raise FileExistsError(target)
    result = score(root)
    if publish:
        save(target,result)
    else:
        compare(result,read(target),'V127 uncertainty')
    print('Matched online forecasts',result['paired']['full']['verification'])
    print('Four steps',result['paired']['full']['all'][3].get('current'))
    print('One-step tilt',result['timing']['all'][0].get('tilt'))
    for key,dest in [('draw',figure),('refresh',refresh_figure),('mixtures',mixture_figure)]:
        if dest:
            from . import spin_figure
            getattr(spin_figure,key)(result,dest)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=robot.ROOT)
    parser.add_argument('--publish',action='store_true')
    parser.add_argument('--figure',type=Path)
    parser.add_argument('--refresh-figure',type=Path)
    parser.add_argument('--mixture-figure',type=Path)
    main(**vars(parser.parse_args()))
