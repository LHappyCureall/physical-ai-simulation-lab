"""Show recorded V124 and V120 outcomes with a two-axis placement readout."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from continual_render import FPS,HZ,digest,save
from guard_lab import robot
from guard_render import select,MODES,sample_ticks,tip
from tools import budget_replay_video as movie
from tools.lateral_replay_video import prepare as map_window
from tools.sequence_video import font
from tools.reserve_video import early_card
from tools.guard_video import contact_card,finish_card
from tools.reserve_replay_video import meter,recovery,guard
from tools.budget_replay_video import (MINT,LILAC,EDGE,INK,MUTED,PANEL,RED,BG,SIZE,KINDS,strip,text,
                                       trace,compare_strokes,plan_map)


NAMES = ('yellow target','red neighbor','green neighbor')


def prepare(rows,meta):
    map_window(rows,meta)
    meta['challenger'] = 'V124    Early contact'
    count = meta['full']['pushes']
    aim = meta['focus']
    other = min(count,2 if aim==3 else 3)
    return list(dict.fromkeys([other,aim]))


def schedule(rows,meta):
    """Hold the selected early contacts on the original shared clock."""
    if meta['direction']=='tip':
        prepare(rows,meta)
        e = meta['tip']
        timeline = sample_ticks(max(rows.values(),key=lambda row:row['end']))
        pauses = {t:int(1.5*FPS) for t in (e['slow_ticks'][0],e['tick'])}
        view = tip.inclination(rows['full']['state'][:,e['body'],3:7].astype(float))
        rows['full']['measured_tilt'] = view
        return timeline,pauses,e['tick']
    timeline,pauses,preview = movie.schedule(rows,meta,focus=prepare(rows,meta))
    return timeline,dict(sorted(pauses.items())),preview


def tip_caption(meta,t):
    """Reveal the forecast first and only use measurements after their own tick."""
    e,b = meta['tip'],meta['full']
    stage = b['stages'][e['push']-1]
    name = NAMES[e['body']]
    if t>=b['end_tick']:
        if e['body'] in e['terminal_missing']:
            return 'LOST POSE',(f"The final RGB-D frame gives no pose for the {name}. "
                                f"Franka stops after {b['pushes']} pushes.")
        return 'FINISH',f"V124 stops at {b['final_mm']:.2f} mm target error and {b['peak_mm']:.2f} mm peak drift."
    if t>=e['peak_drift_tick'] and t>=e['tick']:
        return 'PEAK DRIFT',(f"Peak drift reaches {b['peak_mm']:.2f} mm during "
                             f"{KINDS[e['drift_phase']].lower()}. The limit is 20 mm.")
    if t>=e['tick']:
        if t>=stage['lift_start'] and e['tick']<stage['lift_start']:
            return 'LIFT','The paddle lifts. The running peak still includes every earlier excursion.'
        if t>=e['advance_tick'] and e['tick']<e['advance_tick']:
            return 'ADVANCE',(f"The {name} has already tipped by {e['peak_deg']:.2f}°. "
                              "The paddle now advances.")
        if e['tick']<e['advance_tick']:
            return 'PEAK TILT',(f"The {name} reaches {e['peak_deg']:.2f}° of tilt "
                                "before the paddle advances.")
        return 'PEAK TILT',f"The {name} reaches {e['peak_deg']:.2f}° of tilt at {e['tick']/HZ:.3f} s."
    if b['first_breach'] is not None and t>=b['first_breach']:
        return 'DRIFT LIMIT',(f"Drift exceeds 20 mm at {b['first_breach']/HZ:.3f} s. "
                              "Each slow frame shows one recorded physics tick.")
    if t>=stage['tick'] and e['forecast_peak_mm'] is not None:
        return 'FORECAST',(f"Before push {e['push']}, peak drift is {e['prior_peak_mm']:.2f} mm. "
                           f"The planner forecasts {e['forecast_peak_mm']:.2f} mm.")
    return None


def tip_card(draw,x,row,meta,t):
    """Track measured tilt and displacement on the original 240 Hz clock."""
    e = meta['tip']
    i = min(t,row['end'])
    angle = row['measured_tilt'][i]
    drift = row['peak'][i]
    forecast = e['forecast_peak_mm']
    draw.rounded_rectangle((x+18,212,x+306,378),11,fill=BG)
    title = f"{NAMES[e['body']].upper()}   /   TICK {i}"
    text(draw,x+32,236,title,15,MUTED)
    strip(draw,x+32,256,260,0,EDGE,1)
    for y,label,msg,color in (
        (279,'Forecast drift','N/A' if forecast is None else f'{forecast:.2f} mm',INK),
        (317,'Peak drift',f'{drift:.2f} mm',RED if drift>20. else MINT),
        (355,'Current tilt',f'{angle:.2f}°',RED if angle>=5. else INK)):
        text(draw,x+32,y,label,17,INK)
        text(draw,x+290,y,msg,18,color,2,'rm')


def caption(meta,t):
    a,b = meta['v120'],meta['full']
    if t>=max(a['end_tick'],b['end_tick']):
        status = ('Both pass.' if a['success'] and b['success'] else 'Both fail.' if not (a['success'] or b['success'])
                  else 'V124 passes.' if b['success'] else 'V120 passes.')
        return 'RESULT',(f"{status} V120 ends at {a['final_mm']:.2f} mm with {a['peak_mm']:.2f} mm drift. "
                         f"V124 ends at {b['final_mm']:.2f} mm with {b['peak_mm']:.2f} mm drift.")
    if 'tip' in meta:
        label = tip_caption(meta,t)
        if label:
            return label
    if t>=b['end_tick']:
        return 'FINISH','V124 has stopped. V120 continues on the same simulation clock.'
    s = next(r for r in reversed(b['stages']) if r['tick']<=t)
    k = s['push']
    if k==1:
        return 'TASK','Reach the goal within 10 mm. Both neighbors must stay within 20 mm of their starts.'
    if b['first_breach'] is not None and s['tick']<=b['first_breach']<=t:
        return 'DRIFT LIMIT',(f"A neighbor crosses 20 mm at {b['first_breach']/HZ:.2f} s. "
                              f"The planner predicted {s['forecast_peak_mm']:.2f} mm of peak drift.")
    if a['first_breach'] is not None and s['tick']<=a['first_breach']<=t:
        return 'DRIFT LIMIT',(f"V120 exceeds the 20 mm limit at {a['first_breach']/HZ:.2f} s. "
                              "A later return cannot undo that excursion.")
    state = s['terminal']
    choice = s['decision']
    if k==5 and t<s['tick']+2*HZ and b['stages'][3]['decision']['issued']:
        if b['stages'][3]['decision']['revised']:
            first,last = b['stages'][3]['decision']['revised_endpoints_mm']
            return 'REPLAN',(f"After push four, Franka moves the start of its fifth stroke by {first:.2f} mm "
                             f"and the end by {last:.2f} mm.")
        return 'REPLAN','Franka observed the result of push four. The fifth command matches the original plan.'
    if 'intervention' in s and t<s['lift_start']:
        info = s['intervention']
        actor = info['regression']
        direct = info['without']
        if actor['command']:
            return 'ACTOR',(f"Without the actor term, a different stroke wins. "
                            f"Its largest endpoint shift is {actor['mm']:.2f} mm.")
        if direct['command']:
            return 'RANKING',(f"Removing the early cost changes the stroke by up to {direct['mm']:.2f} mm "
                              "at its endpoints. Only the selected stroke ran.")
        if info['faster']:
            return 'FEEDBACK','The early warning raises RGB-D requests from 15 to 30 Hz for this stroke.'
        p = info['forecast']
        return f'PUSH {k}',(f"V124 predicts {p['peak_mm']:.2f} mm of peak drift on this stroke "
                             f"and a {p['breach']:.1%} chance of crossing 20 mm.")
    if choice['terms'] and t<s['tick']+HZ:
        term = 'return' if 'return_m' in choice['terms'] else 'tilt'
        return 'RANKING',f"Removing the {term} cost changes the first command among these same verified options."
    if s['lift_start']<=t<s['lift_end']:
        seen = [f for f in s['lift_feedback'] if f['change_mm']>=.01 and f['tick']<t]
        if seen:
            change = max(f['change_mm'] for f in seen)
            return 'LIFT GUARD',(f"V124 adjusts the requested XY offset by {change:.3f} mm during lift. "
                                 "The trace shows the measured neighbor drift.")
        return 'LIFT GUARD',(f"V124 requests RGB-D feedback at {s['requested_hz']:g} Hz. "
                             "The arm can retreat along the push direction while lifting.")
    event = next((r for r in meta['changes'] if r['push']==k),None)
    v = s['vector']
    w = s['warning']
    retry = s['rescue']
    if retry:
        return 'RECOVERY',(f"No original stroke passed the drift check. V124 keeps {retry['retained']} of "
                            f"{retry['proposed']} short target pushes for review.")
    if state['joint']:
        if choice['issued']:
            return 'PUSH 4',(f"V124 proposes {state['child_count']} follow-ups and selects a pair. "
                             "Only the first push goes to the arm.")
        return 'PUSH 4',(f"V124 proposes {state['child_count']} follow-ups. "
                         "A single push wins this round of planning.")
    if k==5:
        return 'PUSH 5',f"The expected excess beyond the 10 mm goal radius is {s['finish']['miss_mm']:.2f} mm on this last push."
    if s['finish']['tip']>=.15:
        return 'TILT SCORE',f"The tilt score of {s['finish']['tip']:.3f} passes the 0.15 trigger for 30 Hz feedback."
    q = s['reserve']
    if q['active']:
        if q['selected']:
            return 'EARLY PUSH',(f"V124 keeps {q['kept']} of {q['offered']} extra candidates. It executes a new stroke "
                                 f"with {5-k} more push"+('es' if k==3 else '')+" available.")
        return 'SEARCH',(f"V124 expands the search, keeping {q['kept']} of {q['offered']} extra candidates. "
                         "The original pool supplies the winning stroke.")
    if v['cautious']:
        previous = b['stages'][k-2]['warning']
        origin = 'Winner-only' if previous['source']!='ranked' else 'Prior'
        return 'RISK RESERVE',(f"{origin} forecast gave a {previous['radius_deg']:.1f}° radius "
                               f"and {previous['tail_prob']:.1%} tail risk. V124 adds six review slots.")
    if event:
        return f'PUSH {k}',f"V124 changes the contact on push {k}. The solid arrow shows the command sent to the arm."
    if t>=a['end_tick'] and k==a['pushes']+1 and a['reason']=='no verified trajectory within drift limit':
        return f'PUSH {k}','V120 has stopped. It found no verified trajectory within its predicted drift limit. V124 continues.'
    if w['source']=='shortcut':
        return 'WINNER ONLY','The ranking is settled. V123 still checks angular risk on the chosen stroke.'
    if w['source']=='single':
        return 'WINNER ONLY','One stroke passed the drift check. V123 estimates its angular risk before execution.'
    return f'PUSH {k}',(f"V123 estimates a {w['tail_prob']:.1%} chance of an orientation error "
                         "above 30° after this push.")


def warning(draw,x,stage):
    a = stage['warning']
    tint = movie.MINT if a['radius_deg']<20. and a['tail_prob']<.15 else '#ffbb72'
    draw.rounded_rectangle((x+18,212,x+292,344),11,fill=movie.BG)
    source = {'ranked':'RANKED','shortcut':'WINNER','single':'SINGLE'}[a['source']]
    rate = stage['requested_hz']
    setting = f'{rate:g} Hz set' if rate else 'At rest'
    title = f'V123  /  {source}  /  {setting}'
    movie.text(draw,x+32,237,title,16,movie.MUTED)
    movie.strip(draw,x+32,259,246,0,movie.EDGE,1)
    for y,label,msg in ((283,'Tilt score',f"{stage['finish']['tip']:.3f}"),(321,'P(error > 30°)',f"{a['tail_prob']:.1%}")):
        movie.text(draw,x+32,y,label,16,movie.INK)
        movie.text(draw,x+278,y,msg,18,tint,2,'rm')


def board(canvas,d,x,m,r,meta,t,end,photo,*,layout=robot.arm_layout):
    color = MINT if m=='full' else LILAC
    t = min(t,r['end'])
    done = t == r['end']
    k = min(len(r['actions'])-1,np.searchsorted(r['ticks'],t,side='right')-1)
    change = next((a for a in meta['changes'] if a['push']==k+1 and m=='full'),None)
    alternative = None
    if m=='full' and k in (1,2):
        event = meta[m]['stages'][k]['intervention']
        alternative = next((event[key] for key in ('regression','without') if event[key]['command']),None)
        change = dict(original=alternative['cmd'],executed=r['actions'][k]) if alternative else None
    replan = m=='full' and k==4 and meta[m]['stages'][3]['decision']['revised']
    if replan:
        planned = meta[m]['stages'][3]['decision']['continuation']
        change = dict(original=planned,executed=r['actions'][k])
    version = meta['version']
    title = meta['challenger'] if m=='full' else 'V120    Joint MPC'
    strip(d,x,138,0,34,color,6)
    text(d,x+20,154,title,32,color)
    if done:
        message = ('Both limits met' if meta[m]['success'] else
                   'Drift limit exceeded' if meta[m]['peak_mm']>20 else 'Outside the goal')
        text(d,x+912,154,message,26,MINT if meta[m]['success'] else RED,1,'rm')
    else:
        phase = KINDS[r['phase'][t]]
        prefix = ('Replanned   /   ' if replan else 'Reranked   /   ') if change else ''
        text(d,x+912,154,f'{prefix}Push {k+1} of {len(r["actions"])}   ·   {phase}',
             23,color if change else INK,1,'rm')
    canvas.paste(photo.resize((912,513),Image.Resampling.LANCZOS),(x,193))
    if change and not done:
        if alternative:
            variation = 'NO ACTOR' if event['regression']['command'] else 'NO FEE'
        else:
            variation = 'PUSH 5' if replan else version
        compare_strokes(canvas,x,change,variation)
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
    title = {'gain':'A placement gained','loss':'A placement lost','retry':'An early decision','tip':'A neighbor tips over'}
    text(d,34,81,title[meta['direction']],42)
    text(d,1884,30,f'ISAAC SIM   /   {meta["split"].upper()} {meta["case"]:03d}   /   '
         f'TARGET {meta["shape_ids"][0]}   /   FRICTION {meta["friction"]:.3f}',20,MUTED,2,'rm')
    # Both controllers start with five pushes including the initial probe.
    # The two strips share a scale, even when one policy stops early.
    text(d,654,79,'PUSHES USED',18,MUTED,1)
    for m,y,color in [('v120',67,LILAC),('full',92,MINT)]:
        r = rows[m]
        started = np.count_nonzero(r['ticks'][:-1]<=t)
        for j in range(5):
            strip(d,802+63*j,y,56,0,color if j<started else EDGE,10)
    clock = 'Recorded-state replay   /   Paused' if hold else 'Recorded-state replay'
    if 'tip' in meta:
        lo,hi = meta['tip']['slow_ticks']
        if lo<=t<=hi:
            clock = '8× slower   /   Recorded state'+('   /   Paused' if hold else '')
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
        if mode=='full' and 'tip' in meta and step>=meta['focus']-1:
            tip_card(draw,x,row,meta,t)
            continue
        if mode=='full' and 0<step<len(stages):
            s = stages[step]
            if s['lift_start']<=t<s['lift_end']:
                guard(draw,x,row,s,t)
            elif s['rescue']:
                recovery(draw,x,s)
            elif 'intervention' in s:
                contact_card(image,x+18,212,s['intervention']['forecast'])
            elif s['terminal']['value']:
                finish_card(image,x+18,212,s['finish'],1+int(s['decision']['issued']))
            elif s['reserve']['reach'] is not None:
                early_card(image,x+18,212,s['reserve'])
            else:
                warning(draw,x,s)
        else:
            meter(draw,x,row,meta,mode,t,color)
    return image


def encode(root,capture,out):
    rows,meta,record = movie.verify_data(root,capture,selector=select,layout=robot.arm_layout,
                                         sample_ticks=sample_ticks)
    timeline,pauses,preview = schedule(rows,meta)
    name = {'gain':'action-pair','loss':'regression-pair','retry':'retry-pair','tip':'tip-pair'}[meta['direction']]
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
    if 'tip' in meta:
        record['video'].update(slow_factor=HZ//FPS,slow_ticks=meta['tip']['slow_ticks'])
    save(report,record)
    print(f'{frames} frames at {FPS} fps, poster tick {preview}')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('capture',type=Path)
    cli.add_argument('--out',type=Path)
    args = cli.parse_args()
    encode(args.root,args.capture,args.out or args.root)
