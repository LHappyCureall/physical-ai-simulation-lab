"""V160. Compare V155 and V159 on the same independently issued commands."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from anchor_lab.spin_timing import comparison
from repeat_lab import spin as v148
from steady_lab import spin as v155
from brake_lab.spin import between
from brake_lab.spin_replay import refresh_reference
from brake_lab.score_protocol import reference_uncertainty, rotation_targets
from descent_lab import spin_timing
from descent_lab.score_protocol import compare_live as check_issued
from lateral_lab import score_rollout as replay
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import BOOTSTRAP, SEED
from pose_lab.audit import compare, read
from refine_lab.score_metrics import indices
from unified_lab.arm_score import _scan
from vector_lab.spin_audit import refresh
from . import robot, spin
from .spin_fit import INPUTS, distance, labels as spin_sign


def setup():
    bench = SimpleNamespace(WORLD=robot.SPIN,FROZEN=robot.SPIN155,
                            POLICY=robot.v144.POLICY,TERMINAL=robot.v144.TERMINAL)
    cache = replay.setup(bench=bench,model=spin,reference=v155)
    cache.update(history_from=spin.history_from,reference_history=True)
    return cache


def verify_cases(study):
    expected = {(s,i) for s in robot.FAMILIES for i in range(27)}
    rows = study['cases']
    if (len(rows)!=len(expected) or {(r['split'],r['case']) for r in rows}!=expected
            or any(not set(robot.PAIR).issubset(r) for r in rows)):
        raise ValueError('Expected 108 paired test layouts')


def compare_live(study,mode,cases):
    """Check the forecast at issue time, after the visual preflight."""
    key = 'v124' if mode=='v148' else 'full'
    rows = [dict(split=r['split'],case=r['case'],**{key:r[mode]}) for r in study['cases']]
    return check_issued(dict(cases=rows),key,cases)


def verify_hypotheses(plan,detail):
    """Check all three branches on the command selected after preflight."""
    review = plan['descent128']
    chosen = review['selected']
    if chosen is None or chosen!=plan['horizon']['selected']:
        raise ValueError('No matching issued contact')
    live = review['rows'][chosen]
    for key in ('angular_mass','angular_peak','angular_yaw_deg','momentum_mean',
                'momentum_sd','moment_spread_deg','reverse_prob','switch_prob','angular_update_deg',
                'visual_spread_deg'):
        if np.shape(live[key])!=np.shape(detail[key]):
            raise ValueError('Changed momentum hypotheses')
        np.testing.assert_allclose(live[key],detail[key],rtol=0.,atol=1.e-5,err_msg=key)


def components(root,cases,draws):
    """Reconstruct the labels, including reversal and severe residuals."""
    rows,_ = spin_timing.records(root,cases)
    if not rows:
        return []
    def stack(k):
        return np.stack([r[k] for r in rows])
    net = spin.load()
    s = spin.signals(net['prior'],*(stack(k) for k in INPUTS))
    o = spin.observe(*(stack(k) for k in spin.PAST),stack('props'))
    z = spin.predict(net,s,o)
    p = z['parent']
    # Freeze the V155 context, then mask only the new visual update.
    blind = spin.predict(net,s,dict(o, mask=np.zeros_like(o['mask'])),parent=p)
    plans = {}
    for i,row in enumerate(rows):
        j = row['index']
        if j not in plans:
            case = cases[j]
            path = root/'paired'/case['split']/f"full-{case['case']:03d}.json"
            plans[j] = read(path)['plans']
        verify_hypotheses(plans[j][len(cases[j]['windows'])+1-row['h']],spin.detail(z,i))
    truth = stack('actual')[:,:,0,3:]
    reference,updated = (distance(m['quaternion'],truth) for m in (p,z))
    without_eye = distance(blind['quaternion'],truth)
    profile = stack('profile')
    labels = spin.reversed_spin(profile)
    flips = between(profile)
    peaks = profile[...,4]
    angles = np.degrees(spin.wrap(np.diff(spin.yaw(truth),axis=1,prepend=s['initial139'])))
    def metrics(forecast):
        mass,peak = forecast['angular_mass'],forecast['angular_peak']
        mean = (mass*peak).sum(-1)
        sd = np.sqrt((mass*(peak-mean[...,None])**2).sum(-1))
        sign = (mass.argmax(-1)!=spin_sign(peaks)).astype(float)
        return abs(mean-peaks),sd,sign
    base_error,_,base_sign = metrics(p)
    current_error,sd,current_sign = metrics(z)
    inputs = stack('index')
    scene = np.array([c['split'] for c in cases])[inputs]
    report = []
    for k in range(4):
        ok = stack('h')>k
        issued = [r['windows'][k] for r in rows if r['h']>k]
        for values,field in ((reference,'rotation_reference_deg'),(updated,'rotation_after_deg'),
                             (p['prob'],'tail_reference_prob'),(z['prob'],'tail_prob')):
            np.testing.assert_allclose(values[ok,k],[w[field] for w in issued],rtol=0.,atol=1.e-5)
        def stats(mask):
            idx = np.flatnonzero(mask&ok)
            if not len(idx):
                return dict(windows=0)
            ids = inputs[idx]
            a,b = reference[idx,k],updated[idx,k]
            earlier,current = p['reverse_prob'][idx,k],z['reverse_prob'][idx,k]
            event = labels[idx,k]
            switched = flips[idx,k]
            old_switch,new_switch = p['switch_prob'][idx,k],z['switch_prob'][idx,k]
            return dict(windows=len(idx),layouts=len(set(ids)),angle=comparison(ids,a,b,draws),
                        visual_update=comparison(ids,without_eye[idx,k],b,draws),
                        visual_shift_deg=float(np.mean(abs(np.degrees(
                            z['correction'][idx,k]-blind['correction'][idx,k])))),
                        improved=int((b<a).sum()),below_ten=int((b<10.).sum()),
                        severe=int((b>spin.TAIL).sum()),expected=float(z['prob'][idx,k].sum()),
                        reversal=int(event.sum()),reversal_expected=float(current.sum()),
                        reversal_brier=comparison(ids,(earlier-event)**2,(current-event)**2,draws),
                        switch=int(switched.sum()) if k else None,
                        switch_expected=float(new_switch.sum()) if k else None,
                        switch_brier=(comparison(ids,(old_switch-switched)**2,(new_switch-switched)**2,draws)
                                      if k else None),
                        mean_correction_deg=float(np.mean(abs(np.degrees(z['correction'][idx,k])))),
                        peak_error_mNms=comparison(ids,base_error[idx,k],current_error[idx,k],draws),
                        sign_error=comparison(ids,base_sign[idx,k],current_sign[idx,k],draws),
                        mean_momentum_sd_mNms=float(sd[idx,k].mean()),
                        mean_turn_sd_deg=float(z['moment_spread_deg'][idx,k].mean()))
        report.append(dict(all=stats(True),reversal=stats(labels[:,k]),other=stats(~labels[:,k]),
                           large_turn=stats(abs(angles[:,k])>spin.TAIL),
                           by_scene={name:stats(scene==name) for name in robot.FAMILIES}))
    return report


def analyze(root,study,layouts,cache):
    verify_cases(study)
    paired = {}
    for mode in robot.PAIR:
        # Match the controller that actually issued each command. The V148
        # arm uses V148 as its reference. The new arm compares against V155.
        models = (dict(cache,reference=v148,prior=v148.load(robot.SPIN148))
                  if mode=='v148' else cache)
        panel = replay.analyze(root,'paired',mode,study,models,layouts,compare_live=compare_live)
        panel['reference_model'] = 'v148' if mode=='v148' else 'v155'
        panel['uncertainty_reference'] = reference_uncertainty(panel['cases'])
        compare(panel['all']['4'],panel['four_steps']['4'],'Complete post-probe sequences')
        print(mode,panel['online_estimates'],'verified issued estimates',flush=True)
        paired[mode] = panel
    return paired


def recordings(root):
    return {path.relative_to(root).as_posix():digest(path)
            for path in sorted((root/'paired').glob('*/*')) if path.suffix in ('.json','.npz')}


def audit(root,publish=False):
    root = Path(root)
    rollout,review,image = [root/name for name in ('rollout.json','uncertainty.json','spin.png')]
    if publish and any(p.exists() for p in (rollout,review,image)):
        raise FileExistsError('Choose a new evaluation directory')
    study = read(root/'scores/paired.json')
    files = recordings(root)
    results = dict(weights=digest(robot.SPIN),v148=digest(robot.SPIN148),v155=digest(robot.SPIN155),
                   guide=digest(robot.v144.TERMINAL),bootstrap=BOOTSTRAP,seed=SEED)
    layouts = {}
    for name in robot.FAMILIES:
        folder = root/'paired'/name
        meta = read(folder/'manifest.json')
        if (meta['spin_sha256']!=results['weights'] or meta['spin148_sha256']!=results['v148']
                or meta['spin155_sha256']!=results['v155'] or meta['split']!=name or meta['block']!='paired'):
            raise ValueError('Wrong recording or checkpoint')
        layouts['paired',name] = _scan(folder/'scan.npz',meta['scan_sha256'])[2]
    cache = setup()
    try:
        paired = analyze(root,study,layouts,cache)
    finally:
        cache['engine'].close()
    full = paired['full']
    results.update(paired=paired,targets=rotation_targets(full['all']['4']))
    cases = full['cases']
    draws = indices(cases)
    info = dict(paired_sha256=digest(root/'scores/paired.json'),files=files,
                components=components(root,cases,draws),
                refresh=refresh(cases,draws),refresh_reference=refresh_reference(cases,draws))
    compare(recordings(root),files,'V160 forecasts')
    if publish:
        from .spin_figure import draw
        draw(results,info,image)
        save(rollout,results)
        save(review,info)
    else:
        compare(results,read(rollout),'V160 forecasts')
        compare(info,read(review),'V160 diagnostics')
    print('Four-step eligibility',results['targets'])
    print('Matched forecasts',full['reference']['all']['4'].get('rotation_deg'))
    return results


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
