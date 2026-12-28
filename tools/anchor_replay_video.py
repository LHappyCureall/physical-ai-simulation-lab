"""Show recorded V108 and V46 outcomes with a two-axis placement readout."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from continual_render import FPS,HZ,MODES,digest,save
from anchor_lab import robot
from anchor_render import select
from tools import budget_replay_video as movie
from tools.lateral_replay_video import prepare as map_window
from tools.sequence_video import font
from tools.anchor_video import admission


NAMES = ('yellow target','red neighbor','green neighbor')


def prepare(rows,meta):
    map_window(rows,meta)
    meta['challenger'] = 'V108    Adaptive MPC'
    count = meta['full']['pushes']
    changed = [q['push'] for q in meta['changes'] if q['push']>2]
    second_focus = (meta['reserve'] or changed or [count])[0]
    return list(dict.fromkeys([second_focus,min(2,count)]))


def caption(meta,t):
    a,b = meta['v46'],meta['full']
    if t>=max(a['end_tick'],b['end_tick']):
        label,line = movie.explanation(meta,t)
        return label,line.replace('V60','V108')
    if t>=b['end_tick']:
        return 'FINISH','V108 has stopped. V46 continues on the same simulation clock.'
    s = next(r for r in reversed(b['stages']) if r['tick']<=t)
    k = s['push']
    if k==1:
        return 'TASK','Reach the goal within 10 mm. Both neighbors must stay within 20 mm of their starts.'
    if b['first_breach'] is not None and s['tick']<=b['first_breach']<=t:
        return 'DRIFT LIMIT',(f"A neighbor crosses 20 mm at {b['first_breach']/HZ:.2f} s. "
                              f"The planner predicted {s['forecast_peak_mm']:.2f} mm of peak drift.")
    if a['first_breach'] is not None and s['tick']<=a['first_breach']<=t:
        return 'DRIFT LIMIT',(f"V46 exceeds the 20 mm limit at {a['first_breach']/HZ:.2f} s. "
                              "A later return cannot undo that excursion.")
    event = next((r for r in meta['changes'] if r['push']==k),None)
    fees = s['scores']
    body = NAMES[s['body']]
    v = s['vector']
    if k==2:
        if v['fallback']:
            return 'FALLBACK',(f"V108 sets aside {v['generated']} learned strokes. "
                               f"It restores all {v['retained']} conventional candidates for review.")
        if v['selected'] and a['second'] is not None and a['second']!=s['body']:
            return 'PUSH 2',(f"V46 aims at the {NAMES[a['second']]}. "
                             f"V108 chooses a learned stroke toward the {body}.")
        if v['selected']:
            return 'PUSH 2',f"V108 sends a learned stroke toward the {body}. The support score clears the cutoff."
        if v['kept']:
            return 'PUSH 2',(f"V108 keeps {v['kept']} learned strokes for review. "
                             f"It chooses a conventional stroke toward the {body}.")
        return 'PUSH 2',f"No learned proposal survives screening. V108 chooses a conventional stroke toward the {body}."
    if v['cautious']:
        return 'RISK RESERVE',(f"Angular uncertainty on the last push raises the limit by six. "
                               f"V108 keeps {v['retained']} of {v['candidates']} strokes.")
    if event:
        before,after = [np.asarray(event[q][:4]).reshape(2,2) for q in ('original','executed')]
        difference = after-before
        if np.allclose(difference[0],difference[1]) and np.linalg.norm(difference[0])>.0001:
            mm = 1000.*np.linalg.norm(difference[0])
            return f'PUSH {k}',f"V108 shifts the entire stroke by {mm:.2f} mm. The dashed arrow shows the original candidate."
        return f'PUSH {k}',f"V108 changes the contact on push {k}. The solid arrow shows the command sent to the arm."
    if t>=a['end_tick'] and k==a['pushes']+1 and a['reason']=='no verified trajectory within drift limit':
        return f'PUSH {k}','V46 has stopped. It found no verified trajectory within its predicted drift limit. V108 continues.'
    if k==3 and v['device']=='cuda':
        return 'GPU SCREEN',(f"V108 tests {v['candidates']} strokes under five motion variants. "
                             f"It keeps {v['retained']} for a closer look.")
    if fees['tail_prob'] is not None:
        return f'PUSH {k}',(f"V106 estimates a {fees['tail_prob']:.1%} chance of an orientation error "
                             "above 30° after this push.")
    if s['body']:
        return f'PUSH {k}',f"V108 aims at the {body}. Its displacement still counts from the start of the trial."
    if fees['world_skipped']:
        return f'PUSH {k}','V108 skips the spin forecast. The gap in cost is too large for the rotation term to change the winner.'
    if s['side']:
        return 'SIDE PUSH',f"The side contact starts with {abs(s['lateral_start_mm']):.1f} mm of error across the goal line."
    return f'PUSH {k}',f"The arm forecasts {s['forecast_mm']:.2f} mm of error after the current stroke."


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
    for mode,x,color in zip(MODES,(36,972),(movie.LILAC,movie.MINT),strict=True):
        row = rows[mode]
        stages = meta[mode]['stages']
        if mode=='full' and len(stages)>1 and row['ticks'][1]<=t<row['ticks'][2]:
            admission(image,x+18,212,stages[1]['vector'])
        else:
            meter(draw,x,row,meta,mode,t,color)
    return image


def encode(root,capture,out):
    rows,meta,record = movie.verify_data(root,capture,selector=select,layout=robot.arm_layout)
    timeline,pauses,preview = movie.schedule(rows,meta,focus=prepare(rows,meta))
    name = 'action-pair' if meta['direction']=='gain' else 'regression-pair'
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
