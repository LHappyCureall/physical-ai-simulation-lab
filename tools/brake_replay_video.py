"""Side-by-side recorded-state replay of the V140 and V144 Franka controllers."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from continual_render import FPS,HZ,digest,save
from brake_lab import robot
from tools.focus_replay_video import inset
from brake_render import select,MODES,sample_ticks
from tools.descent_replay_video import schedule as base_schedule,phase,pct,clearance,risk_card,video_clock
from pose_lab.audit import read
from tools import budget_replay_video as movie
from tools.lateral_replay_video import prepare as map_window
from tools.sequence_video import font
from tools.reserve_replay_video import meter
from tools.budget_replay_video import (MINT,LILAC,EDGE,INK,MUTED,PANEL,RED,BG,SIZE,KINDS,strip,text,
                                       trace,compare_strokes,plan_map)

TITLES = dict(peak='Braking during a push',gain='A placement gained',loss='A placement lost')
FILES = dict(peak='peak-pair',gain='action-pair',loss='regression-pair')


def schedule(rows,meta):
    timeline,pauses,preview = base_schedule(rows,meta)
    tick = meta['event']['brake_tick']
    if tick is not None:
        if tick not in timeline:
            raise ValueError('Missing brake frame')
        pauses[tick] = 2*FPS
        preview = tick
    return timeline,pauses,preview


def latest(stage,t):
    return next((x for x in reversed(stage['events']) if x['clock']<=t),None)


def caption(meta,t):
    a,b = meta['v140'],meta['full']
    if t>=max(a['end_tick'],b['end_tick']):
        status = ('Both pass.' if a['success'] and b['success'] else 'Both fail.' if not (a['success'] or b['success'])
                  else 'V144 passes.' if b['success'] else 'V140 passes.')
        return 'RESULT',(f"{status} V140 ends at {a['final_mm']:.2f} mm with {a['peak_mm']:.2f} mm drift. "
                         f"V144 ends at {b['final_mm']:.2f} mm with {b['peak_mm']:.2f} mm drift.")
    if t>=b['end_tick']:
        return 'FINISH','V144 has stopped. V140 continues on the same simulation clock.'
    s = next(r for r in reversed(b['stages']) if r['tick']<=t)
    k = s['push']
    if k==1:
        return 'TASK','Both controllers share the first push. Goal tolerance is 10 mm. Peak neighbor drift is capped at 20 mm.'
    active,f,status = phase(s,t)
    event = meta['event']
    seen = latest(s,t)
    if seen and seen['latched'] and t<=s['events'][-1]['clock']+22:
        return 'BRAKE',(f"Tick {seen['clock']}. Forecast {seen['forecast_mm']:.2f} mm, "
                        f"additional trim {seen['trim_mm']:.2f} mm relative to the inherited servo.")
    if s['recovery'] and s['recovery']['active'] and t<s['tick']+165:
        move = 'changed' if s['recovery']['changed'] else 'kept'
        return 'RECOVERY',f"After the brake, the extra drift penalty {move} the leading proposal on this menu."
    if active and t<s['tick']+174:
        p = active['phase']
        return 'PREDICTION',(f"Before push {k}, the model forecasts {p['push_mm']:.2f} mm of peak drift during pushing "
                              f"and {p['lift_mm']:.2f} mm during lift.")
    if f and f['tick']==event['checked_tick'] and t<f['tick']+52 and event['primary']!=3:
        if event['gained']:
            names = ('target','red neighbor','green neighbor')
            restored = ' and '.join(names[j] for j,(v,w) in enumerate(zip(event['top_visible'],event['visible'])) if w and not v)
            return 'SECOND VIEW',f"At tick {f['tick']}, the side camera restores the {restored}."
        return 'SECOND VIEW','An overhead pose is missing. The second view adds no usable pose at this check.'
    if f and t<f['tick']+228 and f['retreat']:
        if f['stale']:
            return 'WITHDRAW','A pose moved by more than 4 mm. Franka lifts vertically and returns to park.'
        name,gap,need = clearance(f)
        return 'WITHDRAW',(f"The {name} has {gap:.2f} mm estimated clearance. This check needs {need:g} mm. "
                           "Franka lifts and returns to park.")
    if status=='Replacement':
        return 'REPLAN','A different contact passed the clearance screen. Franka will check it with a fresh RGB-D frame.'
    if f and not f['retreat'] and t<f['tick']+52:
        name,gap,need = clearance(f)
        return 'ACCEPT',(f"The {name} has {gap:.2f} mm estimated clearance against a {need:g} mm limit. "
                         "All three checks pass.")
    if (meta['direction']=='peak' and event['push']==k and t>=event['maximum_tick']):
        return 'STROKE PEAK',(f"The model forecast {event['forecast']['peak_mm']:.2f} mm. "
                             f"The measured stroke reached {event['local_peak']:.2f} mm at tick {event['maximum_tick']}.")
    if b['first_breach'] is not None and s['tick']<=b['first_breach']<=t:
        return 'DRIFT LIMIT',(f"V144 crossed 20 mm at {b['first_breach']/HZ:.2f} s. "
                              "A later return cannot erase the peak.")
    if a['first_breach'] is not None and s['tick']<=a['first_breach']<=t:
        return 'DRIFT LIMIT',(f"V140 crossed 20 mm at {a['first_breach']/HZ:.2f} s. "
                              "This trial now fails the drift test.")
    if active and f and not f['retreat'] and t>f['tick']+84:
        return 'LIFT CHECK',(f"The next-stroke forecast gave a {pct(active['phase']['breach'])} probability "
                             f"of crossing 20 mm. The controller also priced later risk.")
    if k==2 and not f and s['tick']<=t<s['tick']+175:
        return 'PLANNING',f"V144 used {s['planning_ms']:.2f} ms for the second decision, including its approach checks. Rendering is excluded."
    if active:
        prior = next(r for r in s['offers'] if r['index']==s['prior'])
        if active['index']!=prior['index']:
            if prior['tip_block']:
                return 'VETO',f"The original choice had {pct(prior['p45'])} predicted tilt risk at 45°, above the 35% limit."
            if prior['sweep_block']:
                return 'VETO',f"The original approach had a {min(prior['gap_mm']):.2f} mm predicted gap. The descent screen needs 1.2 mm."
            if active['command']!=prior['command']:
                return 'NEW CONTACT','The dashed arrow shows the earlier choice. The solid arrow shows the current contact.'
        if f:
            return f'PUSH {k}',(f"V142 estimated a {pct(active['prob'])} chance of missing the target orientation by more than 30° "
                                "on this stroke.")
        info = next(r for r in meta['reviews'] if r['push']==k)
        return 'SCREEN',(f"Across {info['count']} verified queue"+('s' if info['count']!=1 else '')+
                         f", the largest predicted risk of 45° tilt is {pct(info['top_tip'])}.")
    return f'PUSH {k}','Franka checks the current scene again after each push.'


def prediction_card(d,x,r,stage,t,active):
    """Show only observations available up to t. The forecast was made before contact."""
    phase_id = int(r['phase'][t])
    p = active['phase']
    values = [p['approach_mm'],p['push_mm'],p['lift_mm'],p['settle_mm']]
    index = (0,0,1,2,3,3)[phase_id]
    a = stage['tick']
    drift = np.linalg.norm(r['state'][a:t+1,1:,:2].astype(float)-r['state'][0,1:,:2],axis=2).max()*1000.
    d.rounded_rectangle((x+18,211,x+300,434),11,fill=BG)
    live = latest(stage,t)
    if live and t<=stage['events'][-1]['clock']+22:
        alarm = live['latched']
        text(d,x+32,235,'BRAKE   /   HELD' if alarm else 'VISUAL FEEDBACK',16,RED if alarm else MINT)
        strip(d,x+32,253,254,0,EDGE,1)
        for i,(label,value) in enumerate([('Sensor tick',str(live['clock'])),
                                           ('Last drift',f"{live['drift_mm']:.2f} mm"),
                                           ('Forecast',f"{live['forecast_mm']:.2f} mm"),
                                           ('Extra trim',f"{live['trim_mm']:.2f} mm")]):
            y = 272+i*29
            text(d,x+32,y,label,16,MUTED)
            text(d,x+286,y,value,16,INK,1,'rm')
        strip(d,x+32,382,254,0,EDGE,1)
        text(d,x+32,406,'Stroke so far',17,INK)
        text(d,x+286,406,f'{drift:.2f} mm',18,MINT if drift<=20. else RED,1,'rm')
        return
    text(d,x+32,235,'DRIFT FORECAST    /    MM',16,MINT)
    strip(d,x+32,253,254,0,EDGE,1)
    for i,(label,v) in enumerate(zip(('Approach','Push','Lift','Settle'),values)):
        y = 272+i*29
        c = MINT if i==index else MUTED
        text(d,x+32,y,label,16,c)
        strip(d,x+118,y,99,0,EDGE,5)
        strip(d,x+118,y,min(99,round(v*3.3)),0,RED if v>20 else c,5)
        strip(d,x+184,y-6,0,12,INK,1)
        text(d,x+286,y,f'{v:.2f}',16,c,1,'rm')
    strip(d,x+32,382,254,0,EDGE,1)
    text(d,x+32,406,'Stroke so far',17,INK)
    text(d,x+286,406,f'{drift:.2f} mm',18,MINT if drift<=20. else RED,1,'rm')


def board(canvas,d,x,m,r,meta,t,end,photo):
    color = MINT if m=='full' else LILAC
    t = min(t,r['end'])
    done = t==r['end']
    step = np.searchsorted(r['ticks'],t,side='right')-1
    stage = meta[m]['stages'][min(step,len(meta[m]['stages'])-1)]
    active,f,status = phase(stage,t)
    change = None
    if active:
        prior = next(a for a in stage['offers'] if a['index']==stage['prior'])
        if prior['command']!=active['command']:
            change = dict(original=prior['command'],executed=active['command'])
    title = 'V144    Active braking' if m=='full' else 'V140    Reference'
    strip(d,x,138,0,34,color,6)
    text(d,x+20,154,title,32,color)
    if done:
        message = ('Both limits met' if meta[m]['success'] else
                   'Drift limit exceeded' if meta[m]['peak_mm']>20 else 'Outside the goal')
        text(d,x+912,154,message,26,MINT if meta[m]['success'] else RED,1,'rm')
    else:
        tag = KINDS[r['phase'][t]]
        if status in ('Replacement','Withdraw'):
            tag = status
        text(d,x+912,154,f'Action {step+1}   ·   {tag}',24,RED if status=='Withdraw' else INK,1,'rm')
    canvas.paste(photo.resize((912,513),Image.Resampling.LANCZOS),(x,193))
    if active and not done:
        if m=='full' and status!='Withdraw':
            prediction_card(d,x,r,stage,t,active)
        else:
            risk_card(d,x,active,f,status)
        if f and t<f['tick']+228:
            inset(canvas,d,x,r,f)
        elif change:
            compare_strokes(canvas,x,change,'RERANK')
    else:
        meter(d,x,r,meta,m,t,color)
    d.rectangle((x,719,x+911,960),fill=PANEL)
    hide = done or status=='Withdraw'
    if active and not hide:
        # Until the check passes, draw only the proposal physically being approached.
        r = dict(r,actions=[active['command']])
        step = 0
    canvas.paste(plan_map(r,meta['split'],t,step,hide,change,layout=robot.arm_layout,
                          window=meta['map_window']),(x,719))
    trace(d,x+347,749,t,end,r['miss'],'Target error',10,meta['scale_miss'],color,done)
    strip(d,x+347,839,545,0,EDGE,1)
    trace(d,x+347,868,t,end,r['peak'],'Peak drift',20,meta['scale_peak'],color,done)


def frame(rows,meta,t,photos,paused):
    label,detail = caption(meta,t)
    size = 26 if len(detail)>103 else 28
    if font(size,0).getlength(detail)>1620 or font(23,1).getlength(label)>196:
        raise ValueError('Caption is too wide')
    end = max(r['end'] for r in rows.values())
    img = Image.new('RGB',SIZE,BG)
    d = ImageDraw.Draw(img)
    text(d,36,30,'PHYSICAL AI SIMULATION LAB     /     FRANKA     /     V144',19,MINT)
    title = TITLES[meta['direction']]
    text(d,34,81,title,42)
    text(d,1884,30,f'ISAAC SIM   /   {meta["split"].upper()} {meta["case"]:03d}   /   '
         f'TARGET {meta["shape_ids"][0]}   /   FRICTION {meta["friction"]:.3f}',20,MUTED,2,'rm')
    text(d,654,79,'PUSHES USED',18,MUTED,1)
    for m,y,color in [('v140',67,LILAC),('full',92,MINT)]:
        r = rows[m]
        moving = r['phase'][:t]==2
        started = np.count_nonzero(moving[1:]&~moving[:-1])
        for j in range(5):
            strip(d,802+63*j,y,56,0,color if j<started else EDGE,10)
    lo,hi = meta['slow_ticks']
    clock = '4× slower   /   Recorded state' if lo<=t<=hi else 'Recorded-state replay'
    if paused:
        clock += '   /   Paused'
    text(d,1695,79,clock,24,INK,1,'rm')
    text(d,1884,81,f'{t/HZ:.2f} s',30,INK,2,'rm')
    strip(d,36,117,1848,0,EDGE,2)
    strip(d,36,117,round(1848*t/end),0,MINT,3)
    for m,x in zip(MODES,(36,972)):
        board(img,d,x,m,rows[m],meta,t,end,photos[m])
    text(d,36,1016,label,23,MINT)
    strip(d,238,999,0,36,EDGE)
    text(d,264,1015,detail,size,INK,0)
    return img


def verify_pair(record,rows,meta):
    """Compare the public record with the complete source trials and deterministic clock."""
    if record['selection']!=meta or record['physics_steps']!=0 or set(record['capture'])!=set(MODES):
        raise ValueError('Mismatched trials or a nonzero physics clock')
    for mode,row in rows.items():
        capture = record['capture'][mode]
        if capture['ticks']!=sample_ticks(row) or not 0.<=capture['max_tcp_error_mm']<=.1:
            raise ValueError('Unexpected camera times or tip disagreement')
    meta = dict(meta)
    for name,minimum in [('miss',160.),('peak',26.)]:
        meta['scale_'+name] = max(minimum,1.1*max(float(r[name].max()) for r in rows.values()))
    if video_clock(meta,*schedule(rows,meta))!=record['video']:
        raise ValueError('Inconsistent playback clock or scales')


def verify(root,out):
    """The original render frames are temporary. Audit source selection and distributed media."""
    for direction,name in FILES.items():
        report = read(out/(name+'.json'))
        rows,meta = select(root,direction)
        verify_pair(report,rows,meta)
        files = [out/(name+ext) for ext in ('.mp4','.png')]
        if report['checksums']!={file.name:digest(file) for file in files}:
            raise ValueError('Changed movie or poster for '+name)
        print(f"{name} verified on {meta['split']} {meta['case']:03d}")


def encode(root,capture,out):
    rows,meta,record = movie.verify_data(root,capture,selector=select,layout=robot.arm_layout,
                                         sample_ticks=sample_ticks)
    timeline,pauses,preview = schedule(rows,meta)
    name = FILES[meta['direction']]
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
    record.update(video=video_clock(meta,timeline,pauses,preview),
                  checksums={p.name:digest(p) for p in (mp4,poster)})
    if record['video']['frames']!=frames:
        raise RuntimeError('Wrong number of encoded frames')
    save(report,record)
    print(f'{frames} frames at {FPS} fps, poster tick {preview}')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('capture',nargs='?',type=Path)
    cli.add_argument('--verify',action='store_true',help='Check all films against the paired trials')
    cli.add_argument('--out',type=Path)
    args = cli.parse_args()
    if args.verify==(args.capture is not None):
        cli.error('Use either a capture path or --verify')
    if args.verify:
        verify(args.root,args.out or args.root)
    else:
        encode(args.root,args.capture,args.out or args.root)
