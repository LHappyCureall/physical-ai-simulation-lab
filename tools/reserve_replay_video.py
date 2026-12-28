"""Show recorded V116 and V112 outcomes with a two-axis placement readout."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from continual_render import FPS,HZ,digest,save
from reserve_lab import robot
from reserve_render import select,MODES
from tools import budget_replay_video as movie
from tools.lateral_replay_video import prepare as map_window
from tools.sequence_video import font
from tools.reserve_video import early_card
from tools.budget_replay_video import (MINT,LILAC,EDGE,INK,MUTED,PANEL,RED,BG,SIZE,KINDS,strip,text,
                                       trace,compare_strokes,plan_map)


NAMES = ('yellow target','red neighbor','green neighbor')


def prepare(rows,meta):
    map_window(rows,meta)
    meta['challenger'] = 'V116    Anticipatory MPC'
    count = meta['full']['pushes']
    changed = [q['push'] for q in meta['changes'] if q['push']>2]
    primary = meta.get('focus') or (meta['early'] or meta['active'] or meta['recovered'] or meta['reserve']
                                    or changed or [min(2,count)])[0]
    other = 2 if primary!=2 and count>1 else count
    return list(dict.fromkeys([other,primary]))


def schedule(rows,meta):
    """If a lift correction is visible, hold the first camera sample showing the largest one."""
    focus = prepare(rows,meta)
    timeline,pauses,preview = movie.schedule(rows,meta,focus=focus)
    edits = [(f['change_mm'],f['tick'],stage['lift_end']) for stage in meta['full']['stages']
             for f in stage['lift_feedback'] if f['change_mm']>=.01]
    if edits and len(pauses)==2:
        _,tick,end = max(edits)
        shown = timeline[np.searchsorted(timeline,tick+1)]
        if shown<end and shown not in pauses:
            pauses[shown] = pauses.pop(next(iter(pauses)))
    return timeline,dict(sorted(pauses.items())),preview


def caption(meta,t):
    a,b = meta['v112'],meta['full']
    if t>=max(a['end_tick'],b['end_tick']):
        status = ('Both pass.' if a['success'] and b['success'] else 'Both fail.' if not (a['success'] or b['success'])
                  else 'V116 passes.' if b['success'] else 'V112 passes.')
        return 'RESULT',(f"{status} V112 ends at {a['final_mm']:.2f} mm with {a['peak_mm']:.2f} mm drift. "
                         f"V116 ends at {b['final_mm']:.2f} mm with {b['peak_mm']:.2f} mm drift.")
    if t>=b['end_tick']:
        return 'FINISH','V116 has stopped. V112 continues on the same simulation clock.'
    s = next(r for r in reversed(b['stages']) if r['tick']<=t)
    k = s['push']
    if k==1:
        return 'TASK','Reach the goal within 10 mm. Both neighbors must stay within 20 mm of their starts.'
    if meta['direction']=='retry' and k==meta['focus']+1 and t<s['tick']+HZ:
        old = b['stages'][k-3]
        current = b['stages'][k-2]
        return 'PROGRESS',(f"Target error goes from {old['miss_after_mm']:.2f} to {current['miss_after_mm']:.2f} mm. "
                              f"Peak drift is {current['peak_after_mm']:.3f} mm so far.")
    if b['first_breach'] is not None and s['tick']<=b['first_breach']<=t:
        return 'DRIFT LIMIT',(f"A neighbor crosses 20 mm at {b['first_breach']/HZ:.2f} s. "
                              f"The planner predicted {s['forecast_peak_mm']:.2f} mm of peak drift.")
    if a['first_breach'] is not None and s['tick']<=a['first_breach']<=t:
        return 'DRIFT LIMIT',(f"V112 exceeds the 20 mm limit at {a['first_breach']/HZ:.2f} s. "
                              "A later return cannot undo that excursion.")
    if s['lift_start']<=t<s['lift_end']:
        seen = [f for f in s['lift_feedback'] if f['change_mm']>=.01 and f['tick']<t]
        if seen:
            change = max(f['change_mm'] for f in seen)
            return 'LIFT GUARD',(f"V116 adjusts the requested XY offset by {change:.3f} mm during lift. "
                                 "The trace shows the measured neighbor drift.")
        return 'LIFT GUARD',(f"V116 requests RGB-D feedback at {s['requested_hz']:g} Hz. "
                             "The arm can retreat along the push direction while lifting.")
    event = next((r for r in meta['changes'] if r['push']==k),None)
    body = NAMES[s['body']]
    v = s['vector']
    w = s['warning']
    retry = s['rescue']
    if retry:
        return 'RECOVERY',(f"No original stroke passed the drift check. V116 keeps {retry['retained']} of "
                            f"{retry['proposed']} short target pushes for review.")
    q = s['reserve']
    if q['active']:
        if q['selected']:
            return 'EARLY PUSH',(f"V116 keeps {q['kept']} of {q['offered']} extra candidates. It executes a new stroke "
                                 f"with {5-k} more push"+('es' if k==3 else '')+" available.")
        return 'SEARCH',(f"V116 expands the search, keeping {q['kept']} of {q['offered']} extra candidates. "
                         "The original pool supplies the winning stroke.")
    if v['cautious']:
        previous = b['stages'][k-2]['warning']
        origin = 'Winner-only' if previous['source']!='ranked' else 'Prior'
        return 'RISK RESERVE',(f"{origin} forecast gave a {previous['radius_deg']:.1f}° radius "
                               f"and {previous['tail_prob']:.1%} tail risk. V116 adds six review slots.")
    if k==2:
        if v['fallback']:
            command = 'learned' if v['selected'] else 'conventional'
            return 'WIDER POOL',(f"Low support adds eight review slots. V116 selects a {command} stroke "
                                 f"on the {body}.")
        if v['selected'] and a['second'] is not None and a['second']!=s['body']:
            return 'PUSH 2',(f"V112 aims at the {NAMES[a['second']]}. "
                             f"V116 chooses a learned stroke toward the {body}.")
        if v['selected']:
            return 'PUSH 2',f"V116 sends a learned stroke toward the {body}. The support score clears the cutoff."
        if v['kept']:
            return 'PUSH 2',(f"V116 keeps {v['kept']} learned strokes for review. "
                             f"It chooses a conventional stroke toward the {body}.")
        return 'PUSH 2',f"No learned proposal survives screening. V116 chooses a conventional stroke toward the {body}."
    if event:
        return f'PUSH {k}',f"V116 changes the contact on push {k}. The solid arrow shows the command sent to the arm."
    if t>=a['end_tick'] and k==a['pushes']+1 and a['reason']=='no verified trajectory within drift limit':
        return f'PUSH {k}','V112 has stopped. It found no verified trajectory within its predicted drift limit. V116 continues.'
    if w['source']=='shortcut':
        return 'WINNER ONLY','The ranking is settled. V115 still checks angular risk on the chosen stroke.'
    if w['source']=='single':
        return 'WINNER ONLY','One stroke passed the drift check. V115 estimates its angular risk before execution.'
    return f'PUSH {k}',(f"V115 estimates a {w['tail_prob']:.1%} chance of an orientation error "
                         "above 30° after this push.")


def warning(draw,x,stage):
    a = stage['warning']
    tint = movie.MINT if a['radius_deg']<20. and a['tail_prob']<.15 else '#ffbb72'
    draw.rounded_rectangle((x+18,212,x+292,344),11,fill=movie.BG)
    source = {'ranked':'RANKED','shortcut':'WINNER','single':'SINGLE'}[a['source']]
    rate = stage['requested_hz']
    setting = f'{rate:g} Hz set' if rate else 'At rest'
    title = f'V115  /  {source}  /  {setting}'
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


def board(canvas,d,x,m,r,meta,t,end,photo,*,layout=robot.arm_layout):
    color = MINT if m=='full' else LILAC
    t = min(t,r['end'])
    done = t == r['end']
    k = min(len(r['actions'])-1,np.searchsorted(r['ticks'],t,side='right')-1)
    change = next((a for a in meta['changes'] if a['push']==k+1 and m=='full'),None)
    version = meta['version']
    title = meta['challenger'] if m=='full' else 'V112    Recovery MPC'
    strip(d,x,138,0,34,color,6)
    text(d,x+20,154,title,32,color)
    if done:
        message = ('Both limits met' if meta[m]['success'] else
                   'Drift limit exceeded' if meta[m]['peak_mm']>20 else 'Outside the goal')
        text(d,x+912,154,message,26,MINT if meta[m]['success'] else RED,1,'rm')
    else:
        phase = KINDS[r['phase'][t]]
        prefix = ('Revised   /   ' if k==0 else 'Reranked   /   ') if change else ''
        text(d,x+912,154,f'{prefix}Push {k+1} of {len(r["actions"])}   ·   {phase}',
             23,color if change else INK,1,'rm')
    canvas.paste(photo.resize((912,513),Image.Resampling.LANCZOS),(x,193))
    if change and not done:
        compare_strokes(canvas,x,change,version)
    d.rectangle((x,719,x+911,960),fill=PANEL)
    canvas.paste(plan_map(r,meta['split'],t,k,done,change,layout=layout,window=meta.get('map_window')),(x,719))
    trace(d,x+347,749,t,end,r['miss'],'Target error',10,meta['scale_miss'],color,done)
    strip(d,x+347,839,545,0,EDGE,1)
    trace(d,x+347,868,t,end,r['peak'],'Peak drift',20,meta['scale_peak'],color,done)


def layout_frame(rows,meta,t,photos,hold,label,detail):
    end = max(r['end'] for r in rows.values())
    img = Image.new('RGB',SIZE,BG)
    d = ImageDraw.Draw(img)
    text(d,36,30,'PHYSICAL AI SIMULATION LAB     /     FRANKA     /     '+meta['version'],19,MINT)
    title = {'gain':'A placement gained','loss':'A placement lost','retry':'Planning a push ahead'}
    text(d,34,81,title[meta['direction']],42)
    text(d,1884,30,f'ISAAC SIM   /   {meta["split"].upper()} {meta["case"]:03d}   /   '
         f'TARGET {meta["shape_ids"][0]}   /   FRICTION {meta["friction"]:.3f}',20,MUTED,2,'rm')
    # Both controllers start with five pushes including the initial probe.
    # The two strips share a scale, even when one policy stops early.
    text(d,654,79,'PUSHES USED',18,MUTED,1)
    for m,y,color in [('v112',67,LILAC),('full',92,MINT)]:
        r = rows[m]
        started = np.count_nonzero(r['ticks'][:-1]<=t)
        for j in range(5):
            strip(d,802+63*j,y,56,0,color if j<started else EDGE,10)
    clock = 'Recorded-state replay   /   Paused' if hold else 'Recorded-state replay'
    text(d,1695,79,clock,24,INK,1,'rm')
    text(d,1884,81,f'{t/HZ:.2f} s',30,INK,2,'rm')
    strip(d,36,117,1848,0,EDGE,2)
    strip(d,36,117,round(1848*t/end),0,MINT,3)
    for m,x in zip(MODES,(36,972)):
        board(img,d,x,m,rows[m],meta,t,end,photos[m])
    text(d,36,1016,label,23,MINT)
    strip(d,238,999,0,36,EDGE)
    text(d,264,1015,detail,26 if len(detail)>103 else 28,INK,0)
    return img


def guard(draw,x,row,stage,t):
    seen = [f for f in stage['lift_feedback'] if f['tick']<t]
    changes = sum(f['change_mm']>1.e-6 for f in seen)
    draw.rounded_rectangle((x+18,212,x+308,380),11,fill=BG)
    text(draw,x+32,237,f"V114  /  LIFT  /  {stage['requested_hz']:g} Hz",16,MUTED)
    strip(draw,x+32,259,259,0,EDGE,1)
    for y,title,value in ((283,'RGB-D updates',str(len(seen))),
                          (321,'XY changes',str(changes)),
                          (359,'Peak drift',f"{row['peak'][t]:.2f} mm")):
        text(draw,x+32,y,title,16,INK)
        text(draw,x+291,y,value,18,MINT if row['peak'][t]<=20. else RED,2,'rm')


def frame(rows,meta,t,photos,paused):
    label,line = caption(meta,t)
    if font(26 if len(line)>103 else 28,0).getlength(line)>1620:
        raise ValueError('Caption is too wide')
    image = layout_frame(rows,meta,t,photos,paused,label,line)
    draw = ImageDraw.Draw(image)
    for mode,x,color in zip(MODES,(36,972),(movie.LILAC,movie.MINT),strict=True):
        row = rows[mode]
        stages = meta[mode]['stages']
        step = np.searchsorted(row['ticks'],t,side='right')-1
        if mode=='full' and 0<step<len(stages):
            s = stages[step]
            if s['lift_start']<=t<s['lift_end']:
                guard(draw,x,row,s,t)
            elif s['rescue']:
                recovery(draw,x,s)
            elif s['reserve']['reach'] is not None:
                early_card(image,x+18,212,s['reserve'])
            else:
                warning(draw,x,s)
        else:
            meter(draw,x,row,meta,mode,t,color)
    return image


def encode(root,capture,out):
    rows,meta,record = movie.verify_data(root,capture,selector=select,layout=robot.arm_layout)
    timeline,pauses,preview = schedule(rows,meta)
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
