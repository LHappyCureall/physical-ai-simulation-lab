"""V132 gallery with independent per-family RGB-D payloads and tick-aligned actions."""
import base64
import io
import json
import shutil
import zlib

import numpy as np
from PIL import Image

from focus_lab import robot
from focus_lab.score_protocol import verify_cases
from pose_lab.audit import read
from tools.relay_site import trace,stats

ROOT = robot.ROOT
REPO = ROOT.parents[1]
WEB = REPO/'web'
FILMS = ('action','regression','vision',*robot.FAMILIES)


def pack_frame(rgb,depth):
    """JPEG display image, mm optical depth in little-endian uint16, zero for invalid."""
    if (rgb.shape[:2]!=depth.shape or rgb.shape[2:]!=(3,) or rgb.dtype!=np.uint8
            or depth.shape not in ((360,640),(320,512))):
        raise ValueError('Unexpected RGB-D geometry')
    good = np.isfinite(depth) & (depth>0.) & (depth<65.535)
    if not good.any():
        raise ValueError('Empty depth exposure')
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream,format='JPEG',quality=85)
    mm = np.zeros(depth.shape,dtype='<u2')
    mm[good] = np.maximum(1,np.rint(depth[good]*1000.))
    return [base64.b64encode(b).decode('ascii') for b in (stream.getvalue(),zlib.compress(mm.tobytes(),6))]


def cameras(z,frames,images):
    if [f['tick'] for f in frames]!=z['pre_ticks'].tolist():
        raise ValueError('Wrong pre-contact exposure clock')
    aux = dict(zip(map(int,z['aux_ticks']),zip(z['aux_rgb'],z['aux_depth'],strict=True),strict=True))
    result = []
    for f,rgb,depth in zip(frames,z['pre_rgb'],z['pre_depth'],strict=True):
        side = aux.get(f['tick'])
        if (side is not None)!=f['requested']:
            raise ValueError('Missing or spurious second camera')
        result.append(dict(f,frame=len(images)))
        images.append([pack_frame(rgb,depth),pack_frame(*side) if side is not None else None])
    return result


def record(src,case,forecasts,images):
    split,i = case['split'],case['case']
    arms = [trace(src,m,i,case[m]) for m in robot.PAIR]
    if arms[0]['poses'][:2]!=arms[1]['poses'][:2]:
        raise ValueError('Unequal initial state or probe')
    current = case['full']
    with np.load(src/f'full-{i:03d}.npz',allow_pickle=False) as z:
        views = cameras(z,current['preflight'],images)
        controls = []
        actions = z['actions']
        for f,t,delta in zip(current['servo'],z['servo_ticks'],z['servo_delta'],strict=True):
            if f['tick']!=t:
                raise ValueError('Feedback clock mismatch')
            cmd = actions[f['stroke']]
            u = cmd[2:4]-cmd[:2]
            u = u/max(np.linalg.norm(u),1.e-9)
            controls.append(dict(f,along=float(1000.*(u@delta)),
                                 left=float(1000.*np.array([-u[1],u[0]])@delta)))
    if (split,i)!=(forecasts['split'],forecasts['case']):
        raise ValueError('Wrong forecast population')
    steps = forecasts['windows'][0]['steps'] if forecasts['windows'] else []
    if len(steps)+1!=len(current['strokes']):
        raise ValueError('Missing open-loop forecast')
    keys = ('rotation_reference_deg','rotation_after_deg','tail_prob','tail_reference_prob','radius_deg')
    search = {}
    for s in current['searches']:
        d = s['descent128']
        search[s['stroke']+1] = dict(allowed=s['allowed'],verified=s['verified'],issued=s['issued'],
                                    body=s['body'],tested=s['evaluated'],without=s['without_update'],
                                    proposal=d['proposed'] if d else None)
    return dict(split=split,case=i,arms=arms,views=views,feedback=controls,probe=current['probe'],
                search=search,errors=[{k:e[k] for k in keys} for e in steps])


def export():
    study = read(ROOT/'scores/paired.json')
    control = read(ROOT/'scores/ablate.json')
    verify_cases(study,'paired')
    verify_cases(control,'ablate')
    fore = read(ROOT/'rollout.json')['paired']['full']
    images,layouts = {s:[] for s in robot.FAMILIES},[]
    for c,w in zip(study['cases'],fore['cases'],strict=True):
        layouts.append(record(ROOT/'paired'/c['split'],c,w,images[c['split']]))
    n = sum(map(len,images.values()))
    current = study['focus']['by_mode']['full']
    if n!=current['preflight']['frames'] or current['preflight']['refreshed']!=sum(
            side is not None for frames in images.values() for top,side in frames):
        raise ValueError('Camera totals differ from the score')
    films = {s:dict(i=next(i for i,r in enumerate(layouts) if r['split']==s),push=2)
             for s in robot.FAMILIES}
    for key in FILMS[:3]:
        m = read(ROOT/(key+'-pair.json'))['selection']
        j = next(i for i,r in enumerate(layouts) if (r['split'],r['case'])==(m['split'],m['case']))
        event = next(f for f in layouts[j]['views'] if f['tick']==m['event']['checked_tick'])
        if event['gained']!=m['event']['gained'] or event['stroke']+1!=m['focus']:
            raise ValueError('Movie observation differs from the independent replay')
        films[key] = dict(i=j,push=m['focus'])
    shapes = {s:[(1000*a).round(3).tolist() for a in robot.arm_layout(s)] for s in robot.FAMILIES}
    risk = read(ROOT/'uncertainty.json')['paired']['full']
    payload = dict(layouts=layouts,films=films,tiles=shapes,primary=stats(study,robot.PAIR),
                   paired=study['paired']['v128_vs_full'],gate=read(ROOT/'promotion.json'),
                   focus=study['focus'],risk={g:risk[g] for g in ('all','repeat')},
                   controls=stats(control,robot.CONTROLS))
    return payload,images


def write(name,assignment,data):
    body = json.dumps(data,separators=(',',':'),allow_nan=False)
    (WEB/f'focus-{name}.js').write_text(assignment+' = '+body+'\n',encoding='utf8',newline='\n')


def main():
    from focus_lab.score_report import archive
    study,images = export()
    archive(ROOT,REPO/'examples/v132-review.zip')
    write('data','const focus132',study)
    for split,frames in images.items():
        write(split,'window.focusFrames.'+split,frames)
    for f in FILMS:
        for ext in ('mp4','png'):
            name = f'{f}-pair.{ext}'
            shutil.copyfile(ROOT/name,WEB/('v132-'+name))
    print(len(study['layouts']),'layouts,',sum(map(len,images.values())),'preflight checks')


if __name__=='__main__':
    main()
