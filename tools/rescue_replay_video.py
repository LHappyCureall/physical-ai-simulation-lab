"""Show recorded V112 and V46 outcomes with a two-axis placement readout."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from continual_render import FPS,HZ,MODES,digest,save
from rescue_lab import robot
from rescue_render import select
from tools import budget_replay_video as movie
from tools.lateral_replay_video import prepare as map_window
from tools.sequence_video import font
from tools.rescue_video import admission


NAMES = ('yellow target','red neighbor','green neighbor')


def prepare(rows,meta):
    map_window(rows,meta)
    meta['challenger'] = 'V112    Recovery MPC'
    count = meta['full']['pushes']
    changed = [q['push'] for q in meta['changes'] if q['push']>2]
    primary = meta.get('focus') or (meta['recovered'] or meta['winner_reserve'] or meta['reserve']
                                    or changed or [min(2,count)])[0]
    other = 2 if primary!=2 and count>1 else count
    return list(dict.fromkeys([other,primary]))


def caption(meta,t):
    a,b = meta['v46'],meta['full']
    if t>=max(a['end_tick'],b['end_tick']):
        if meta['direction']=='retry':
            status = 'Both fail.' if not (a['success'] or b['success']) else 'Result.'
            return 'RESULT',(f"{status} V46 ends at {a['final_mm']:.2f} mm with {a['peak_mm']:.2f} mm drift. "
                             f"V112 ends at {b['final_mm']:.2f} mm with {b['peak_mm']:.2f} mm drift.")
        label,line = movie.explanation(meta,t)
        return label,line.replace('V60','V112')
    if t>=b['end_tick']:
        return 'FINISH','V112 has stopped. V46 continues on the same simulation clock.'
    s = next(r for r in reversed(b['stages']) if r['tick']<=t)
    k = s['push']
    if k==1:
        return 'TASK','Reach the goal within 10 mm. Both neighbors must stay within 20 mm of their starts.'
    if meta['direction']=='retry' and k==meta['focus']+1 and t<s['tick']+HZ:
        old = b['stages'][k-3]
        current = b['stages'][k-2]
        return 'AFTER RETRY',(f"Target error falls from {old['miss_after_mm']:.2f} to {current['miss_after_mm']:.2f} mm. "
                              f"Peak drift is {current['peak_after_mm']:.3f} mm so far.")
    if b['first_breach'] is not None and s['tick']<=b['first_breach']<=t:
        return 'DRIFT LIMIT',(f"A neighbor crosses 20 mm at {b['first_breach']/HZ:.2f} s. "
                              f"The planner predicted {s['forecast_peak_mm']:.2f} mm of peak drift.")
    if a['first_breach'] is not None and s['tick']<=a['first_breach']<=t:
        return 'DRIFT LIMIT',(f"V46 exceeds the 20 mm limit at {a['first_breach']/HZ:.2f} s. "
                              "A later return cannot undo that excursion.")
    event = next((r for r in meta['changes'] if r['push']==k),None)
    body = NAMES[s['body']]
    v = s['vector']
    w = s['warning']
    retry = s['rescue']
    if retry:
        return 'RECOVERY',(f"No original stroke passed the drift check. V112 keeps {retry['retained']} of "
                            f"{retry['proposed']} short target pushes for review.")
    if v['cautious']:
        previous = b['stages'][k-2]['warning']
        origin = 'Winner-only' if previous['source']!='ranked' else 'Prior'
        return 'RISK RESERVE',(f"{origin} forecast gave a {previous['radius_deg']:.1f}° radius "
                               f"and {previous['tail_prob']:.1%} tail risk. V112 adds six review slots.")
    if k==2:
        if v['fallback']:
            command = 'learned' if v['selected'] else 'conventional'
            return 'WIDER POOL',(f"Low support adds eight review slots. V112 selects a {command} stroke "
                                 f"on the {body}.")
        if v['selected'] and a['second'] is not None and a['second']!=s['body']:
            return 'PUSH 2',(f"V46 aims at the {NAMES[a['second']]}. "
                             f"V112 chooses a learned stroke toward the {body}.")
        if v['selected']:
            return 'PUSH 2',f"V112 sends a learned stroke toward the {body}. The support score clears the cutoff."
        if v['kept']:
            return 'PUSH 2',(f"V112 keeps {v['kept']} learned strokes for review. "
                             f"It chooses a conventional stroke toward the {body}.")
        return 'PUSH 2',f"No learned proposal survives screening. V112 chooses a conventional stroke toward the {body}."
    if event:
        return f'PUSH {k}',f"V112 changes the contact on push {k}. The solid arrow shows the command sent to the arm."
    if t>=a['end_tick'] and k==a['pushes']+1 and a['reason']=='no verified trajectory within drift limit':
        return f'PUSH {k}','V46 has stopped. It found no verified trajectory within its predicted drift limit. V112 continues.'
    if w['source']=='shortcut':
        return 'WINNER ONLY','The ranking is settled. V111 still checks angular risk on the chosen stroke.'
    if w['source']=='single':
        return 'WINNER ONLY','One stroke passed the drift check. V111 estimates its angular risk before execution.'
    return f'PUSH {k}',(f"V111 estimates a {w['tail_prob']:.1%} chance of an orientation error "
                         "above 30° after this push.")


def warning(draw,x,stage):
    a = stage['warning']
    tint = movie.MINT if a['radius_deg']<20. and a['tail_prob']<.15 else '#ffbb72'
    draw.rounded_rectangle((x+18,212,x+292,344),11,fill=movie.BG)
    source = {'ranked':'RANKED','shortcut':'WINNER','single':'SINGLE'}[a['source']]
    rate = stage['requested_hz']
    setting = f'{rate:g} Hz set' if rate else 'At rest'
    title = f'V111  /  {source}  /  {setting}'
    movie.text(draw,x+32,237,title,16,movie.MUTED)
    movie.strip(draw,x+32,259,246,0,movie.EDGE,1)
    for y,label,msg in ((283,'Radius',f"{a['radius_deg']:.1f}°"),(321,'P(error > 30°)',f"{a['tail_prob']:.1%}")):
        movie.text(draw,x+32,y,label,16,movie.INK)
        movie.text(draw,x+278,y,msg,18,tint,2,'rm')


def recovery(draw,x,stage):
    detail = stage['rescue']
    old = detail['primary']['review']
    draw.rounded_rectangle((x+18,212,x+305,350),11,fill=movie.BG)
    movie.text(draw,x+32,236,'V109    /    SHORT RETRY',16,movie.MUTED)
    movie.strip(draw,x+32,256,259,0,movie.EDGE,1)
    for y,title,val in ((281,'Passed check',f"0 of {len(old)}"),
                        (322,'Retry review',f"{detail['retained']} of {detail['proposed']}")):
        movie.text(draw,x+32,y,title,16,movie.INK)
        movie.text(draw,x+291,y,val,18,movie.MINT,2,'rm')


def meter(draw,x,row,meta,mode,t,color):
    t = min(row['end'],t)
    k = min(len(row['actions'])-1,np.searchsorted(row['ticks'],t,side='right')-1)
    s = meta[mode]['stages'][k]
    draw.rounded_rectangle((x+18,212,x+292,344),11,fill=movie.BG)
    def label(y,name,value,tint):
        movie.text(draw,x+32,y,name,16,movie.MUTED)
        movie.text(draw,x+278,y,value,18,tint,2,'rm')
    for y,name,key in [(237,'ALONG','longitudinal'),(277,'ACROSS','lateral')]:
        v = abs(row[key][t])
        label(y,name,f'{v:.2f} mm',color)
    movie.strip(draw,x+32,298,246,0,movie.EDGE,1)
    if t==row['end']:
        value = 'Stopped'
    elif k==0:
        value = 'Probe'
    else:
        value = NAMES[s['body']].title()
    label(321,'AIM',value,movie.INK)


def frame(rows,meta,t,photos,paused):
    label,line = caption(meta,t)
    if font(26 if len(line)>103 else 28,0).getlength(line)>1620:
        raise ValueError('Caption is too wide')
    image = movie.frame(rows,meta,t,photos,paused,layout=robot.arm_layout,caption=caption)
    draw = ImageDraw.Draw(image)
    if meta['direction']=='retry':
        draw.rectangle((30,51,631,111),fill=movie.BG)
        title = 'A retry, then failure' if not meta['full']['success'] else 'A shorter push'
        movie.text(draw,34,81,title,42)
    for mode,x,color in zip(MODES,(36,972),(movie.LILAC,movie.MINT),strict=True):
        row = rows[mode]
        stages = meta[mode]['stages']
        step = np.searchsorted(row['ticks'],t,side='right')-1
        if mode=='full' and 0<step<len(stages) and stages[step].get('rescue'):
            recovery(draw,x,stages[step])
        elif mode=='full' and len(stages)>1 and row['ticks'][1]<=t<row['ticks'][2]:
            admission(image,x+18,212,stages[1]['vector'])
        elif mode=='full' and len(stages)>1 and row['ticks'][2]<=t<row['end']:
            warning(draw,x,stages[np.searchsorted(row['ticks'],t,side='right')-1])
        else:
            meter(draw,x,row,meta,mode,t,color)
    return image


def encode(root,capture,out):
    rows,meta,record = movie.verify_data(root,capture,selector=select,layout=robot.arm_layout)
    timeline,pauses,preview = movie.schedule(rows,meta,focus=prepare(rows,meta))
    name = {'gain':'action-pair','loss':'regression-pair','retry':'retry-pair'}[meta['direction']]
    out.mkdir(parents=True,exist_ok=True)
    mp4,poster,report = [out/(name+ext) for ext in ('.mp4','.png','.json')]
    if any(p.exists() for p in (mp4,poster,report)):
        raise FileExistsError('Choose an unused comparison output')
    args = ['ffmpeg','-n','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
            '-r',str(FPS),'-i','-','-an','-c:v','libx264','-threads','1','-pix_fmt','yuv420p',
            '-crf','16','-movflags','+faststart',str(mp4)]
    frames = 0
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        for t in timeline:
            photos = {}
            for m in MODES:
                tick = min(rows[m]['end'],t)
                with Image.open(capture/'frames'/m/f'{tick:05d}.png') as source:
                    if source.size!=(960,540):
                        raise ValueError('Unexpected scene resolution')
                    photos[m] = source.convert('RGB')
            panel = frame(rows,meta,t,photos,t in pauses)
            if t==preview:
                panel.save(poster)
            data = panel.tobytes()
            count = 1+pauses.get(t,0)+(3*FPS if t==timeline[-1] else 0)
            for _ in range(count):
                proc.stdin.write(data)
            frames += count
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Movie encoder failed')
    record.update(video=dict(geometry=movie.SIZE,frames=frames,fps=FPS,poster_tick=preview,
                             pause_extra_frames=pauses,final_extra_frames=3*FPS,
                             physics_clock='240 Hz shared, clamp each view at its own last tick',
                             miss_scale_mm=meta['scale_miss'],peak_scale_mm=meta['scale_peak']),
                  checksums={p.name:digest(p) for p in (mp4,poster)})
    save(report,record)
    print(f'{frames} frames at {FPS} fps, poster tick {preview}')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('capture',type=Path)
    cli.add_argument('--out',type=Path)
    args = cli.parse_args()
    encode(args.root,args.capture,args.out or args.root)
