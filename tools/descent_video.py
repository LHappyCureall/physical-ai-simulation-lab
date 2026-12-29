"""V128. Synchronized first-trial films including the overhead descent observation."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from descent_lab.robot import FAMILIES
from pose_lab.audit import read
from tools.passage_video import plan_map
from tools.refine_video import BASE,FPS,PANEL,SIZE,sensor,series,signals
from tools.sequence_video import BG,INK,MINT,SUB,RED,YELLOW,EDGE,font

STAGES = ('Overhead approach','Lower the paddle','Push','Lift','Return to park','Settle')
BODIES = ('Yellow target','Red neighbor','Green neighbor')
HZ = 240


def camera(z,t):
    """Display whichever of the three acquisition streams was sampled last."""
    rgb,stamp,msg,servo = sensor(z,t)
    j = np.searchsorted(z['pre_ticks'],t,side='right')-1
    if j>=0 and z['pre_ticks'][j]>stamp:
        n = np.isfinite(z['pre_pose'][j]).all(-1).sum()
        return z['pre_rgb'][j],z['pre_ticks'][j],'Descent check',f'{n} / 3 poses visible'
    return rgb,stamp,'Visual feedback' if servo else 'At rest',msg if servo else 'RGB-D registration'


def approach(plan,tick):
    """Find the proposal in flight. Never show the replacement before the retreat."""
    d = plan.get('descent128')
    if not d:
        return None,'',None
    pick = d['proposed']
    stage = 'Awaiting RGB-D'
    last = None
    for f in d['checks']:
        if tick<f['tick']:
            break
        last = f
        if f['retreat']:
            # The vertical and parking legs of an abandoned approach take 228 ticks.
            if tick<f['tick']+228 or f['next'] is None:
                stage = 'Retreat to park'
                break
            pick = f['next']
            stage = 'Check replacement'
        else:
            stage = 'Descent accepted'
    return pick,stage,last


def check(log,z,frames):
    clock = z['studio_ticks']
    if (int(z['hz'])!=HZ or not len(clock) or len(frames)!=len(clock)
            or not np.array_equal(clock,np.arange(0,len(z['state']),HZ//FPS))):
        raise ValueError('Invalid studio clock')
    actions,plans = z['actions'],log['plans']
    if not len(actions) or len(log['actions'])!=len(actions) or len(z['ticks'])!=len(actions)+1:
        raise ValueError('Missing actions')
    if len(plans) not in (len(actions),len(actions)+1):
        raise ValueError('Unexpected decision count')
    samples = []
    for k,p in enumerate(plans):
        if k<len(actions):
            np.testing.assert_array_equal(p['commands'][0],actions[k])
        elif p['commands']:
            raise ValueError('Extra dispatched command')
        d = p.get('descent128')
        if not d:
            if k and p['commands']:
                raise ValueError('Missing approach review')
            continue
        if not k:
            raise ValueError('Unexpected probe review')
        pending = d['proposed']
        for f in d['checks']:
            if (pending!=f['index'] or d['rows'][pending]['blocked'] or f['tick']<z['ticks'][k]
                    or f['tick']>=(z['ticks'][k+1] if k<len(actions) else len(z['state']))
                    or z['phase'][f['tick']-1]!=1):
                raise ValueError('Descent check differs from capture')
            samples.append(f['tick'])
            if f['retreat']:
                pending = f['next']
        if pending!=d['selected'] or (pending is not None)!=(k<len(actions)):
            raise ValueError('Unexpected descent selection')
        if pending is not None:
            np.testing.assert_array_equal(p['horizon']['finalists'][pending]['commands'][0],actions[k])
    if len(z['pre_pose'])!=len(samples) or len(z['pre_rgb'])!=len(samples):
        raise ValueError('Incomplete descent stream')
    np.testing.assert_array_equal(z['pre_ticks'],samples)


def frame(studio,z,plans,curves,split,t,done=False):
    image = Image.new('RGB',SIZE,BG)
    d = ImageDraw.Draw(image)
    def text(x,y,s,size=19,color=INK,style=0,anchor='lm'):
        face = font(size,style)
        d.text((x,y),s,font=face,anchor=anchor,fill=color)

    k = min(int(np.searchsorted(z['ticks'],t,side='right')-1),len(plans)-1)
    plan = plans[k]
    review = plan.get('descent128')
    pick,stage,last = approach(plan,t)
    a,b = curves
    dist,peak,side = (x[t] for x in a)
    group = split.upper()+(' LANE' if split in ('west','east') else ' FRICTION')
    text(36,29,'PHYSICAL AI SIMULATION LAB     /     V128',18,MINT,1)
    text(36,76,'Franka   /   Checking the approach',36,INK,1)
    text(1564,32,f'ISAAC SIM    /    {group}    /    PAIR 000',19,SUB,2,'rm')
    text(1564,77,'Measured motion    ·    240 Hz physics',21,INK,0,'rm')
    image.paste(studio,(36,116))
    candidate = None
    if pick is not None:
        candidate = plan['horizon']['finalists'][pick]
    draft = dict(predicted=candidate['path']) if candidate else plan
    plan_map(image,z,draft,k,t,done or candidate is None)
    if candidate and not done:
        r = review['rows'][pick]
        d.rounded_rectangle((54,134,354,303),9,fill=BG)
        text(70,155,'PROPOSAL   /   BEFORE DESCENT',15,SUB,1)
        d.line((70,175,338,175),fill=EDGE)
        gap = min(r['gap_mm'])
        tilt = max(p[2] for p in r['tilt_prob'])
        fee = 1000.*candidate.get('learn128',{}).get('fee_m',0.)
        n = sum(row is not None and row['blocked'] for row in review['rows'])
        probability = '<0.1%' if 0.<tilt<.001 else f'{tilt:.1%}'
        values = [('Min. sweep gap',f'{gap:+.2f} mm'),('Max P(tilt ≥ 45°)',probability),
                  ('RL adjustment',f'{fee:+.2f} mm') if 'learn128' in candidate else
                  ('Blocked options',str(n))]
        for j,(name,v) in enumerate(values):
            text(70,198+39*j,name,16,SUB,1)
            text(338,198+39*j,v,18,MINT,2,'rm')
        d.rounded_rectangle((54,553,399,638),10,fill=BG)
        text(71,577,f'PROPOSAL {pick+1:02d}    /    '+BODIES[candidate['body']].upper(),16,SUB,1)
        text(71,610,stage,22,YELLOW if last and last['retreat'] else MINT,1)
    d.rounded_rectangle((1016,116,1564,656),13,fill=PANEL)
    rgb,stamp,kind,message = camera(z,t)
    text(1038,145,'LATEST RGB-D OBSERVATION',17,SUB,1)
    text(1542,145,f'{stamp/HZ:.2f} s',18,MINT,2,'rm')
    image.paste(Image.fromarray(rgb).resize((504,284),Image.Resampling.LANCZOS),(1038,169))
    text(1038,480,kind,19,SUB)
    text(1542,480,message,19,MINT,2,'rm')
    d.line((1038,508,1542,508),fill=EDGE)
    for j,(name,v,c) in enumerate((('Target error    /    10 mm goal',dist,MINT if dist<=10 else INK),
                                 ('Lateral error',side,INK),
                                 ('Peak drift    /    20 mm limit',peak,MINT if peak<=20 else RED))):
        text(1038,537+44*j,name,20)
        text(1542,537+44*j,f'{v:.2f} mm',23,c,2,'rm')
    text(36,694,'DISTANCE TO GOAL    /    mm',18,SUB,1)
    text(393,694,'V124   early contact',18,BASE,1)
    text(615,694,'V128   descent checks',18,MINT,1)
    text(996,694,f'{t/HZ:.2f} s',20,INK,2,'rm')
    scale,length = max(170.,np.max(a[0]),np.max(b[0])),max(len(a[0]),len(b[0]))-1
    for v in (150,100,50,10):
        y = 865-137*v/scale
        text(76,y,str(v),16,SUB,2,'rm')
        d.line((92,y,995,y),fill=EDGE if v>10 else YELLOW)
    for u in z['ticks'][1:-1]:
        x = 92+903*u/length
        d.line((x,728,x,864),fill=EDGE)
    for track,color in ((b[0],BASE),(a[0],MINT)):
        series(d,92,728,903,137,track,length if done else t,length,scale,color)
    if done:
        ok = dist<=10 and peak<=20
        title = 'Joint success' if ok else ('Displacement exceeded' if peak>20 else 'Outside goal')
        count = len(z['pre_ticks'])
        retreats = sum(f['retreat'] for p in plans for f in p.get('descent128',{}).get('checks',[]))
        checks = 'CHECK' if count==1 else 'CHECKS'
        exits = 'RETREAT' if retreats==1 else 'RETREATS'
        text(1038,699,f'FINAL    /    {count} VISUAL {checks}    /    {retreats} {exits}',18,SUB,1)
        text(1038,746,title,32,MINT if ok else RED,1)
        for j,(name,track,c) in enumerate((('V124',b,BASE),('V128',a,MINT))):
            text(1038,803+j*40,name,20,c,1)
            text(1542,803+j*40,f'{track[0][-1]:.2f} mm error   /   {track[1][-1]:.2f} mm peak',
                 19,INK,2,'rm')
    else:
        phase = STAGES[int(z['phase'][max(0,t-1)])]
        if stage=='Retreat to park':
            phase = stage
        text(1038,699,f'ACTION {k+1}    /    5 AVAILABLE',18,SUB,1)
        text(1038,746,phase,31,INK,1)
        text(1038,803,f'TCP height   {1000.*z["tcp"][t,2]:.1f} mm',20,MINT,2)
        count = np.searchsorted(z['pre_ticks'],t,side='right')
        text(1542,803,f'Checks   {count}',20,INK,2,'rm')
        note = 'Probe to estimate friction and mass'
        if candidate:
            note = f'Predicted drift   /   {candidate["peak_mm"]:.2f} mm'
            if last and last['index']==pick:
                delta = np.subtract(last['gap_mm'],last['limits_mm'])
                j = int(np.argmin(delta))
                gap,limit = last['gap_mm'][j],last['limits_mm'][j]
                note = f'{BODIES[j]} gap   {gap:.2f} mm   /   need {limit:.1f} mm'
                if last['stale']:
                    note = 'Withdraw after the pose shifted over 4 mm'
        text(1038,845,note,19,SUB)
    return image


def encode(root,split):
    if split not in FAMILIES or any((root/f'{split}-pair.{ext}').exists() for ext in ('mp4','png')):
        raise ValueError('Use a fresh family output')
    folder = root/'paired'/split
    if (folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists():
        raise ValueError('Incomplete family')
    log = read(folder/'full-000.json')
    if (log['mode'],log['case'],log['split'])!=('full',0,split):
        raise ValueError('Unexpected trial')
    with np.load(folder/'full-000.npz',allow_pickle=False) as src:
        z = dict(src)
    with np.load(folder/'v124-000.npz',allow_pickle=False) as other:
        for k in ('initial','goal'):
            np.testing.assert_array_equal(z[k],other[k])
        curves = signals(z),signals(other)
    frames = sorted((folder/'frames').glob('*.jpg'))
    check(log,z,frames)
    ticks = z['studio_ticks']
    preview = int(ticks[len(ticks)//2])
    if len(z['pre_ticks']):
        preview = z['pre_ticks'][0]+16
        for p in log['plans']:
            for f in p.get('descent128',{}).get('checks',[]):
                if f['retreat']:
                    preview = f['tick']+16
    poster = int(np.searchsorted(ticks,preview).clip(0,len(ticks)-1))
    args = ['ffmpeg','-n','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
            '-s','1600x900','-r',str(FPS),'-i','-','-an','-c:v','libx264','-threads','1',
            '-pix_fmt','yuv420p','-crf','16','-movflags','+faststart',str(root/f'{split}-pair.mp4')]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as encoder:
        for i,(t,jpg) in enumerate(zip(ticks,frames,strict=True)):
            with Image.open(jpg) as photo:
                studio = photo.convert('RGB')
            if studio.size!=(960,540):
                raise ValueError('Unexpected studio camera resolution')
            panel = frame(studio,z,log['plans'],curves,split,t)
            if i==poster:
                panel.save(root/f'{split}-pair.png')
            encoder.stdin.write(panel.tobytes())
        end = frame(studio,z,log['plans'],curves,split,len(z['state'])-1,True).tobytes()
        for _ in range(3*FPS):
            encoder.stdin.write(end)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Video encoding failed')


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('split',choices=FAMILIES)
    encode(**vars(parser.parse_args()))
