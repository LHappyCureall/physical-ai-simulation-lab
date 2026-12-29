"""Show a gained or lost V60 placement with synchronized V46 replay and actual drift."""
from argparse import ArgumentParser
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation

from continual_render import HZ,FPS,MODES,camera_digest,digest,samples,save
from budget_render import select
from budget_lab.robot import arm_layout
from pose_lab.geometry import CELL
from tools.continual_replay_video import (SIZE,BG,PANEL,INK,MUTED,EDGE,MINT,LILAC,RED,YELLOW,
                                          KINDS,S,MAP,strip,text,trace)


@lru_cache(maxsize=8)
def tiles(split,layout=arm_layout):
    corners = np.array([[-1.,-1.],[-1.,1.],[1.,1.],[1.,-1.]])*CELL/2.
    return tuple(np.concatenate([p[:,None,:]+corners,np.zeros((len(p),4,1))],axis=2)
                 for p in layout(split))


def plan_map(row,split,t,k,done,change,*,layout=arm_layout,window=None):
    """Measured state in an orthographic XY view. Arrows show proposed commands."""
    w,h = MAP
    view = Image.new('RGB',(S*w,S*h),'#132838')
    d = ImageDraw.Draw(view)
    cx,cy,dx,dy = window or (.516,0.,.397,.316)
    scale = min(w/dx,h/dy)*S
    center = np.array([cx,cy])
    def point(p):
        return (np.asarray(p)[...,:2]-center)*[scale,-scale]+[w*S/2,h*S/2]
    def ring(p,r,color,width=2,fill=None):
        x,y = point(p)
        d.ellipse((x-r,y-r,x+r,y+r),outline=color,width=width*S,fill=fill)
    def arrow(u,ghost=False):
        a,b = point(u[:2]),point(u[2:4])
        direction = b-a
        length = np.linalg.norm(direction)
        direction /= length
        sides = np.array([direction[1],-direction[0]])*S*5.
        tail = b-direction*S*10.
        color = '#aec2d3' if ghost else '#f6ffff'
        if ghost:
            for distance in np.arange(0.,length-10*S,S*8.):
                d.line([tuple(a+distance*direction),tuple(a+(distance+4*S)*direction)],fill=color,width=S*2)
        else:
            d.line([tuple(a),tuple(tail)],fill='#0a1522',width=S*6)
            d.line([tuple(a),tuple(tail)],fill=color,width=S*3)
        d.polygon([tuple(b),tuple(tail+sides),tuple(tail-sides)],fill=color)
    for l in np.arange(-.2,.201,.05):
        x,y = point(center+l)
        d.line((x,0,x,h*S),fill='#203848',width=S)
        d.line((0,y,w*S,y),fill='#203848',width=S)
    state = row['state']
    for i in (0,1,2):
        pose = state[t,i]
        cells = tiles(split,layout)[i]
        xy = Rotation.from_quat(pose[3:7]).apply(cells.reshape(-1,3))+pose[:3]
        for vertices in point(xy).reshape(-1,4,2):
            d.polygon(list(map(tuple,vertices)),fill=('#af942e','#c55442','#39875c')[i])
    trail = point(state[:t+1:2,0])
    if len(trail)>1:
        d.line(list(map(tuple,trail)),fill=YELLOW,width=S*3)
    for j in (1,2):
        ring(state[0,j],scale*.020,MUTED,width=1)
        ring(state[t,j],S*4,INK,width=1,fill='#182330')
    ring(row['goal'],scale*.010,INK,width=2)
    ring(state[t,0],S*4,'#17222f',width=1,fill=YELLOW)
    if not done:
        if change:
            arrow(change['original'],True)
        arrow(row['actions'][k])
    return view.resize(MAP,Image.Resampling.LANCZOS)


def compare_strokes(canvas,x,event,version='V60'):
    """Magnify the two nominal commands in the same XY frame at decision time."""
    a,b = (np.asarray(event[name][:4]).reshape(2,2) for name in ('original','executed'))
    points = np.vstack((a,b))
    center = (points.max(0)+points.min(0))/2.
    span_x,span_y = np.maximum(np.ptp(points,axis=0),.02)
    scale = min(86./span_y,210./span_x)
    card = Image.new('RGB',(270*S,176*S),'#0b1c2b')
    draw = ImageDraw.Draw(card)
    for i in range(6):
        strip(draw,(35+i*40)*S,48*S,0,88*S,EDGE,S)
    for j in range(3):
        strip(draw,20*S,(50+40*j)*S,230*S,0,EDGE,S)
    for cmd,color,ghost in ((a,'#ffb776',True),(b,MINT,False)):
        start,finish = ((cmd-center)*[scale,-scale]+[135.,91.])*S
        length = np.linalg.norm(finish-start)
        direction = (finish-start)/length
        wings = np.array([-direction[1],direction[0]])*S*5.
        tail = finish-10.*S*direction
        if ghost:
            for u in np.arange(0.,length-8.*S,10*S):
                draw.line([tuple(start+direction*u),tuple(start+direction*(u+6*S))],fill=color,width=S*3)
        else:
            draw.line([tuple(start),tuple(tail)],fill=color,width=S*3)
        p,q = start
        r = S*4.
        draw.ellipse((p-r,q-r,p+r,q+r),fill=color)
        draw.polygon(list(map(tuple,(finish,tail+wings,tail-wings))),fill=color)
    text(draw,15*S,20*S,version+'   /   COMMANDS',17*S,MUTED)
    text(draw,15*S,155*S,'Before',18*S,'#ffb776')
    text(draw,255*S,155*S,'Selected',18*S,MINT,1,'rm')
    canvas.paste(card.resize((270,176),Image.Resampling.LANCZOS),(x+622,217))


def board(canvas,d,x,m,r,meta,t,end,photo,*,layout=arm_layout):
    color = MINT if m=='full' else LILAC
    t = min(t,r['end'])
    done = t == r['end']
    k = min(len(r['actions'])-1,np.searchsorted(r['ticks'],t,side='right')-1)
    change = next((a for a in meta['changes'] if a['push']==k+1 and m=='full'),None)
    version = meta.get('version','V60')
    title = meta.get('challenger','V60    Budget planner') if m=='full' else 'V46    Baseline'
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


def explanation(meta,t):
    loser,winner = ('v46','full') if meta['direction']=='gain' else ('full','v46')
    v = {'v46':'V46','full':'V60'}
    failed = meta[loser]
    if t>=max(meta[m]['end_tick'] for m in MODES):
        if failed['stages'][-1]['hand_impulse_Ns']==0. and failed['peak_mm']<=20.:
            return 'RESULT',(f"{v[winner]} meets both limits. {v[loser]} records no hand impulse on its last push "
                             f"and misses by {failed['final_mm']:.2f} mm.")
        reasons = []
        if failed['final_mm']>10.:
            reasons.append(f"finishes {failed['final_mm']:.2f} mm from the goal")
        if failed['peak_mm']>20.:
            reasons.append(f"moves a neighbor {failed['peak_mm']:.1f} mm")
        return 'RESULT',f"{v[winner]} meets both limits. {v[loser]} "+" and ".join(reasons)+"."
    if failed['first_breach'] is not None and t>=failed['first_breach']:
        at = failed['first_breach']/HZ
        return 'DRIFT LIMIT',f"{v[loser]} exceeds the 20 mm limit at {at:.2f} s. Peak drift counts every physics tick."
    if t>=meta['full']['end_tick'] and meta['v46']['end_tick']>meta['full']['end_tick']:
        stopped = min(MODES,key=lambda m:meta[m]['end_tick'])
        return 'FINISH',f"{v[stopped]} has stopped. The other arm continues on the same simulation clock."
    for stage in reversed(meta['full']['stages']):
        if stage['tick']>t:
            continue
        push = stage['push']
        if (push==2 and t>=meta['v46']['end_tick'] and meta['v46']['pushes']==1 and
                meta['v46']['reason']=='no verified trajectory within drift limit'):
            return 'PUSH 2','V46 finds no plan within its predicted drift limit and stops after the probe. V60 continues.'
        changed = next((a for a in meta['changes'] if a['push']==push),None)
        if changed:
            a,b = (np.asarray(changed[k]) for k in ('original','executed'))
            shift = 1000.*np.linalg.norm(a[:2]-b[:2])
            if changed['original_body']==0 and changed['executed_body']!=0:
                item = 'red' if changed['executed_body']==1 else 'green'
                line = f'V60 switches from pushing the target to moving the {item} neighbor.'
            elif changed['original_body'] and changed['executed_body']==0:
                line = 'V60 chooses the yellow target over moving a neighbor. The dashed arrow shows the earlier plan.'
            elif np.linalg.norm(a[:4]-b[:4])<1.e-7:
                line = f'V60 changes the stroke duration from {a[4]:.2f} s to {b[4]:.2f} s.'
            elif np.linalg.norm(a[2:4]-b[2:4])<1.e-7:
                line = f'V60 shifts the start of its stroke by {shift:.1f} mm and keeps the same endpoint.'
            else:
                line = f'V60 shifts its start by {shift:.1f} mm and chooses a new endpoint.'
            if t>=meta['v46']['end_tick'] and meta['full']['end_tick']-meta['v46']['end_tick']>=HZ:
                line = 'V46 has stopped. '+line
            return f'PUSH {push}',line
        if push==4 and stage['predecessors'] is not None:
            return 'PUSH 4',f"Two pushes remain. V60 screens {stage['predecessors']} approach positions for the last push."
        if push==5:
            return 'LAST PUSH','V60 has one push left. Both the goal tolerance and the neighbor limit must hold.'
        if stage['body']:
            return f'PUSH {push}','V60 moves a neighbor. Drift is measured from its original center throughout the episode.'
        if push<=len(meta['v46']['stages']) and meta['v46']['stages'][push-1]['body']:
            return f'PUSH {push}','V46 moves a neighbor. V60 chooses another push on the yellow target.'
        if push>1:
            return f'PUSH {push}','The yellow line follows the target center. White arrows show the planned pusher strokes.'
        break
    return 'TASK','Place the yellow center within 10 mm of the goal. Keep both neighbors within 20 mm of their start.'


def frame(rows,meta,t,photos,hold=False,*,layout=arm_layout,caption=explanation):
    end = max(r['end'] for r in rows.values())
    img = Image.new('RGB',SIZE,BG)
    d = ImageDraw.Draw(img)
    text(d,36,30,'PHYSICAL AI SIMULATION LAB     /     FRANKA     /     '+meta.get('version','V60'),19,MINT)
    text(d,34,81,'A placement gained' if meta['direction']=='gain' else 'A placement lost',42)
    text(d,1884,30,f'ISAAC SIM   /   {meta["split"].upper()} {meta["case"]:03d}   /   '
         f'TARGET {meta["shape_ids"][0]}   /   FRICTION {meta["friction"]:.3f}',20,MUTED,2,'rm')
    # Both controllers start with five pushes including the initial probe.
    # The two strips share a scale, even when one policy stops early.
    text(d,654,79,'PUSHES USED',18,MUTED,1)
    for m,y,color in [('v46',67,LILAC),('full',92,MINT)]:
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
        board(img,d,x,m,rows[m],meta,t,end,photos[m],layout=layout)
    label,detail = caption(meta,t)
    text(d,36,1016,label,23,MINT)
    strip(d,238,999,0,36,EDGE)
    text(d,264,1015,detail,26 if len(detail)>103 else 28,INK,0)
    return img


def schedule(rows,meta,*,focus=None):
    """Pause at selected decisions without interpolating poses or shifting either camera clock."""
    stop = max(row['end'] for row in rows.values())
    timeline = [*range(0,stop,HZ//FPS),stop]
    sequence = [c['push'] for c in meta['changes']] if focus is None else focus
    if not sequence:
        sequence = [len(rows['full']['actions'])]
    pauses = {}
    for push in sequence[-2:]:
        lo,hi = rows['full']['ticks'][push-1:push+1]
        idx = np.flatnonzero(rows['full']['phase'][lo:hi]==2)+lo
        pauses[timeline[np.searchsorted(timeline,idx[0])]] = int(1.5*FPS)
    preview = timeline[np.searchsorted(timeline,idx[2*len(idx)//3])]
    return timeline,pauses,preview


def verify_data(root,capture,*,selector=select,layout=arm_layout,sample_ticks=samples):
    record = json.loads((capture/'capture.json').read_text(encoding='utf8'))
    stored = record['selection']
    kwargs = dict(split=stored['split'],case=stored['case']) if stored['named'] else {}
    rows,meta = selector(root,stored['direction'],**kwargs)
    if (stored!=meta or record['physics_steps']!=0
            or [a.tolist() for a in layout(meta['split'])]!=meta['offsets_m']):
        raise ValueError('Wrong source recordings or clock')
    for m,r in rows.items():
        stream = record['capture'][m]
        ticks = sample_ticks(r)
        if (stream['ticks'] != ticks or stream['max_tcp_error_mm']>.1
                or stream['sha256'] != camera_digest(capture/'frames'/m,ticks)):
            raise ValueError('Unexpected sample sequence or TCP difference')
    for name,minimum in [('miss',160.),('peak',26.)]:
        meta['scale_'+name] = max(minimum,1.1*max(float(r[name].max()) for r in rows.values()))
    return rows,meta,record


def encode(root,capture,dest,*,selector=select,layout=arm_layout,caption=explanation,prepare=None):
    rows,meta,record = verify_data(root,capture,selector=selector,layout=layout)
    focus = prepare(rows,meta) if prepare else None
    timeline,pauses,preview = schedule(rows,meta,focus=focus)
    name = 'action-pair' if meta['direction']=='gain' else 'regression-pair'
    dest.mkdir(parents=True,exist_ok=True)
    mp4 = dest/(name+'.mp4')
    poster = dest/(name+'.png')
    report = dest/(name+'.json')
    if any(p.exists() for p in (mp4,poster,report)):
        raise FileExistsError('Select an empty output location')
    args = ['ffmpeg','-n','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
            '-s','1920x1080','-r',str(FPS),'-i','-','-an','-c:v','libx264','-threads','3',
            '-pix_fmt','yuv420p','-crf','16','-movflags','+faststart',str(mp4)]
    frames = 0
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        for t in timeline:
            photos = {}
            for m in MODES:
                tick = min(rows[m]['end'],t)
                with Image.open(capture/'frames'/m/f'{tick:05d}.png') as source:
                    if source.size != (960,540):
                        raise ValueError('Unexpected scene resolution')
                    photos[m] = source.convert('RGB')
            panel = frame(rows,meta,t,photos,hold=t in pauses,layout=layout,caption=caption)
            if t == preview:
                panel.save(poster)
            data = panel.tobytes()
            count = 1+pauses.get(t,0)+(3*FPS if t==timeline[-1] else 0)
            for _ in range(count):
                proc.stdin.write(data)
            frames += count
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoding failed')
    record.update(video=dict(geometry=SIZE,frames=frames,fps=FPS,poster_tick=preview,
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
