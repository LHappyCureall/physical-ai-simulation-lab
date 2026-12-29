"""Project the V128 evidence and real preflight frames onto an offline-capable study page."""
import base64
import io
import json
import shutil
import zlib

import numpy as np
from PIL import Image

from descent_lab import robot
from descent_lab.score_protocol import verify_cases
from pose_lab.audit import read
from tools.relay_site import trace,stats

ROOT = robot.ROOT
REPO = ROOT.parents[1]
WEB = REPO/'web'
MODES = ('v124','full')
FILMS = ('action','regression','retry','retreat',*robot.FAMILIES)


def pack_frame(rgb,depth):
    """Encode the studio inspector separately. The original floating point inputs remain in NPZ."""
    if (rgb.shape!=(360,640,3) or depth.shape!=(360,640)
            or not np.isfinite(depth).all() or (depth<=0).any() or depth.max()>=65.535):
        raise ValueError('Invalid calibrated view')
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream,format='JPEG',quality=82)
    mm = np.rint(depth*1000.).astype('<u2')
    return [base64.b64encode(b).decode('ascii') for b in (stream.getvalue(),zlib.compress(mm.tobytes(),6))]


def record(src,case,forecasts,images):
    name,i = case['split'],case['case']
    arms = [trace(src,mode,i,case[mode]) for mode in MODES]
    for mode,a in zip(MODES,arms):
        row = case[mode]
        a['abort'] = row['abort']
        a['stop'] = row['stop_reason']
        a['crossing'] = row['crossing']
        if a['abort']:
            # Retain the last executed endpoint in the plot, and separately show the terminal verdict.
            a['abort']['ticks'] = row['abort_ticks']
    current = case['full']
    q = {}
    for s in current['searches']:
        k = s['stroke']+1
        d = s['descent128']
        q[k] = dict(review=s['review'],allowed=s['allowed'],d=d,other=s['alternatives'])
    frames = current['preflight']
    with np.load(src/f'full-{i:03d}.npz',allow_pickle=False) as z:
        if [f['tick'] for f in frames]!=z['pre_ticks'].tolist():
            raise ValueError('Wrong exposure clock')
        for f,rgb,depth in zip(frames,z['pre_rgb'],z['pre_depth'],strict=True):
            d = q[f['stroke']+1]['d']
            rec, = [r for r in d['checks'] if r['tick']==f['tick']]
            if rec['index']!=f['index'] or rec['visible']!=f['visible']:
                raise ValueError('Inconsistent visibility or approach')
            rec.update(frame=len(images),ms=f['ms'],rise=f['rise_mm'])
            images.append(pack_frame(rgb,depth))
    if (name,i)!=(forecasts['split'],forecasts['case']):
        raise ValueError('Wrong forecast population')
    errors = [[e['rotation_reference_deg'],e['rotation_after_deg'],e['radius_deg']]
              for e in forecasts['windows'][0]['steps']] if forecasts['windows'] else []
    if len(errors)+1!=len(current['strokes']):
        raise ValueError('Missing forecast')
    return dict(split=name,case=i,arms=arms,search=q,errors=errors)


def export():
    study = read(ROOT/'scores/paired.json')
    ablation = read(ROOT/'scores/ablate.json')
    verify_cases(study,'paired')
    verify_cases(ablation,'ablate')
    fore = read(ROOT/'rollout.json')['paired']['full']
    images,layouts = [],[]
    for c,w in zip(study['cases'],fore['cases'],strict=True):
        layouts.append(record(ROOT/'paired'/c['split'],c,w,images))
    if len(images)!=study['full']['preflight_updates']:
        raise ValueError('Missing live images')
    films = {s:dict(i=next(i for i,r in enumerate(layouts) if r['split']==s),push=2)
             for s in robot.FAMILIES}
    for key in ('action','regression','retry'):
        m = read(ROOT/(key+'-pair.json'))['selection']
        films[key] = dict(i=next(i for i,r in enumerate(layouts)
                          if (r['split'],r['case'])==(m['split'],m['case'])),push=m['focus'])
    branches = read(ROOT/'checkpoints/audit.json')['rows']
    roster = read(ROOT/'learning/training.json')['branches']['roster']
    for r,v in zip(branches,roster,strict=True):
        if any(r[k]!=v[k] for k in ('split','case','source','push')) or not r['eligible']:
            raise ValueError('Misaligned training decision')
        for m in ('stay','swap'):
            r[m]['reward'] = v[m][-1]
    shapes = {s:[(1000*a).round(3).tolist() for a in robot.arm_layout(s)] for s in robot.FAMILIES}
    outcome = read(ROOT/'promotion.json')
    probes = read(ROOT/'divergence.json')
    for case,obs in zip(layouts,probes['rows'],strict=True):
        if (case['split'],case['case'])!=(obs['split'],obs['case']) or any(
                obs[m]['success']!=a['ok'] for m,a in zip(MODES,case['arms'])):
            raise ValueError('Mismatch in the paired probe audit')
        case['probe'] = obs
    shadow = read(ROOT/'shadow.json')
    expected = [(c['split'],c['case'],j+1) for c in study['cases']
                for j in range(1,len(c['v124']['strokes']))]
    if expected!=[(r['split'],r['case'],r['push']) for r in shadow['rows']]:
        raise ValueError('Missing baseline approaches')
    if shadow['summary']['contacts']!=study['v124']['descent']['postprobe_contacts']:
        raise ValueError('Baseline contact count mismatch')
    boundary = read(ROOT/'boundary/audit.json')
    if boundary['independent'] or [r['offset'] for r in boundary['rows']]!=list(range(-6,15)):
        raise ValueError('Wrong sensitivity test')
    payload = dict(layouts=layouts,films=films,tiles=shapes,primary=stats(study,MODES),
                   boundary=boundary,
                   shadow={k:v for k,v in shadow.items() if k!='sources'},
                   paired=study['paired']['v124_vs_full'],branches=branches,gate=outcome,
                   spin=fore['reference']['all']['4'],descent=study['full']['descent'],
                   controls=stats(ablation,robot.BLOCKS['ablate'][2]),
                   incident=read(ROOT/'incident.json'),recovery=read(ROOT/'example/audit.json'))
    return payload,images


def main():
    from descent_lab.score_report import archive
    study,images = export()
    archive(ROOT,REPO/'examples/v128-review.zip')
    for file,name,payload in [('data','descent128',study),('frames','camera128',images)]:
        body = json.dumps(payload,separators=(',',':'),allow_nan=False)
        (WEB/f'descent-{file}.js').write_text(f'const {name} = '+body+'\n',encoding='utf8',newline='\n')
    for f in FILMS:
        for ext in ('mp4','png'):
            name = f'{f}-pair.{ext}'
            shutil.copyfile(ROOT/name,WEB/('v128-'+name))
    print(len(study['layouts']),'layouts,',len(images),'preflight frames')


if __name__=='__main__':
    main()
