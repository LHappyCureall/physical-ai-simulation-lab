"""V148. Recorded Franka comparisons and studio views, with a reproducible selection index."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation

from focus_lab.score_trace import fingerprint,load
from object_lab.observations import digest
from pose_lab.audit import read
from pose_lab.geometry import CELL
from repeat_lab import robot
from tools.brake_video import brake_clock,feedback
from tools.descent_video import HZ,STAGES,camera,check
from tools.sequence_video import font


FAMILIES = robot.FAMILIES
SIZE = 1920,1080
KINDS = ('early','lateral','gain','loss')
ROOT = robot.ROOT
WEB = ROOT.parents[1]/'web'
BG,INK,SUB,EDGE = '#09141d','#f3f5f2','#a8bdca','#2c4655'
PANEL,MAP,GRID = '#122633','#0a1b27','#183240'
GOLD,RED,GREEN = '#ffe676','#ff8063','#77df96'
BLUE,MINT,PINK = '#8ec1ff','#60ead2','#e6afff'
EPS = 1.e-6
HOLD = 45


def signals(z):
    xy = z['state'][:,:,:2].astype(float)
    if not np.isfinite(xy).all() or len(xy)!=len(z['phase'])+1 or int(z['hz'])!=HZ:
        raise ValueError('Invalid capture clock or poses')
    error = 1000.*np.linalg.norm(xy[:,0]-z['goal'],axis=1)
    drift = 1000.*np.linalg.norm(xy[:,1:]-xy[0,1:],axis=2)
    return error,np.maximum.accumulate(drift.max(axis=1))


def outcome(z):
    error,drift = signals(z)
    return dict(final_mm=float(error[-1]),peak_mm=float(drift[-1]),
                success=bool(error[-1]<=10. and drift[-1]<=20.))


def collect(root):
    """Inspect all layouts. Read the lightweight state and event fields first."""
    rows = []
    for split in FAMILIES:
        folder = root/'paired'/split
        if (folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists():
            raise ValueError('Incomplete paired split')
        meta = read(folder/'manifest.json')
        if (meta['split'],meta['block'],set(meta['modes']))!=(split,'paired',set(robot.PAIR)):
            raise ValueError('Unexpected trial protocol')
        for case in range(27):
            row = dict(split=split,case=case)
            for mode in robot.PAIR:
                f = folder/f'{mode}-{case:03d}'
                record = read(f.with_suffix('.json'))
                if (record['split'],record['case'],record['mode'])!=(split,case,mode):
                    raise ValueError('Wrong recording')
                with np.load(f.with_suffix('.npz'),allow_pickle=False) as data:
                    z = {k:data[k] for k in ('goal','phase','state','hz','servo_ticks','ticks')}
                row[mode] = outcome(z)
                if mode=='full':
                    row['rows'] = brake_clock(z,record['events'])
                    row['pushes'] = [int(t+np.flatnonzero(z['phase'][t:q]==2)[0])
                                     for t,q in zip(z['ticks'],z['ticks'][1:])]
            rows.append(row)
    return rows


def select(rows):
    """Prioritize observed interventions. Never infer an outcome from a score alone."""
    active = [(r,i,e) for r in rows for i,events in enumerate(r['rows']) for e in events]
    choices = {}
    for key,field in (('early','early_trim_mm'),('lateral','lateral_mm')):
        candidates = [(r,i,e) for r,i,e in active if abs(e[field])>EPS]
        if not candidates:
            raise ValueError('No measured intervention for '+key)
        # Prefer a contact that later triggers the inherited guard as well.
        def rank(item):
            r,i,e = item
            later = any(q['base_alarm'] and q['global_tick']>e['global_tick'] for q in r['rows'][i])
            return key=='early' and later,abs(e[field]),-e['tick']
        choices[key] = max(candidates,key=rank)
    for key in ('gain','loss'):
        win = key=='gain'
        candidates = [r for r in rows if r['full']['success']==win and r['v144']['success']!=win]
        if not candidates:
            raise ValueError('No opposite outcome for '+key)
        def difference(r):
            return max(abs(r['full'][m]-r['v144'][m]) for m in ('final_mm','peak_mm'))
        r = max(candidates,key=difference)
        # Hold the final push of the V148 continuation. Prefer a visible control request.
        i = len(r['rows'])-1
        e = max(r['rows'][i],key=lambda x:(x['trim_mm']+abs(x['lateral_mm']),-abs(x['tick']-72)),
                default=dict(global_tick=r['pushes'][i]+32))
        choices[key] = r,i,e
    return {key:dict(split=r['split'],case=r['case'],push=i+1,tick=e['global_tick'],
                     full=r['full'],v144=r['v144'],
                     **{m:e.get(m,0.) for m in ('early_trim_mm','base_trim_mm','lateral_mm')})
            for key,(r,i,e) in choices.items()}


def timeline(last,focus):
    """30 fps, 1/4 speed in a 0.7 s window with a pause at the measured exposure."""
    if not 0<focus<last:
        raise ValueError('Focus outside trajectory')
    left,right = max(0,focus-96),min(last,focus+72)
    before = list(range(0,left,8))+list(range(left,focus,2))
    after = list(range(focus+2,right,2))+list(range(right,last,8))
    return before+[focus]*HOLD+after+[last]*75,len(before)


def trajectory(root,split,case,mode):
    stem = root/'paired'/split/f'{mode}-{case:03d}'
    z,log = load(stem,(split,case,mode))
    rows = brake_clock(z,log['events'])
    if not np.array_equal(z['ticks'],log['ticks']) or not log['shared_probe']:
        raise ValueError('Missing action boundaries or shared probe')
    checksums = {ext:digest(stem.with_suffix('.'+ext)) for ext in ('npz','json')}
    return dict(z=z,log=log,rows=rows,curves=signals(z),hashes=checksums)


def pair(root,entry):
    items = [trajectory(root,entry['split'],entry['case'],m) for m in robot.PAIR]
    a,b = (i['z'] for i in items)
    if fingerprint(a)!=fingerprint(b) or not np.array_equal(a['goal'],b['goal']):
        raise ValueError('Recorded probes or goals differ')
    return items


def label(d,x,y,string,size=20,color=INK,face=0,anchor='lm'):
    d.text((x,y),string,font=font(size,face),fill=color,anchor=anchor)


def dot(d,p,r,color,width=0):
    x,y = p
    d.ellipse((x-r,y-r,x+r,y+r),fill=None if width else color,outline=color,width=width)


def header(d,title,subtitle):
    for i,col in enumerate((GOLD,RED,GREEN)):
        x = 50+i*15
        d.rounded_rectangle((x,28,x+10,46),2,fill=col)
    label(d,108,37,'PHYSICAL AI SIMULATION LAB     /     FRANKA     /     ISAAC SIM',19,SUB,1)
    label(d,48,89,title,41,INK,1)
    label(d,1870,37,'CONTROL STUDIES     /     148',20,MINT,2,'rm')
    label(d,1870,88,subtitle,27,INK,1,'rm')


def bounds(items):
    xy = np.vstack([a['z']['state'][:,:,:2].reshape(-1,2) for a in items]+[items[0]['z']['goal']])
    lo,hi = xy.min(0)-.072,xy.max(0)+.072
    return .5*(lo+hi),min(np.array([510.,315.])/(hi-lo))


def overhead(a,t,scene,scale):
    """Orthographic analysis, positioned from the measured rigid transforms."""
    z = a['z']
    center,s = scale
    w,h = 516,328
    canvas = Image.new('RGB',(2*w,2*h),MAP)
    d = ImageDraw.Draw(canvas)
    def xy(x):
        return (x-center)*[2.*s,-2.*s]+[w,h]
    for i in range(-8,26):
        x,y = xy(np.full(2,i*.05))
        d.line((x,0,x,2*h),fill=GRID,width=2)
        d.line((0,y,2*w,y),fill=GRID,width=2)
    state = z['state']
    for j,color in enumerate((GOLD,RED,GREEN)):
        if j:
            dot(d,xy(state[0,j,:2]),.040*s,color,2)
        trail = xy(state[:t+1:2,j,:2])
        if len(trail)>1:
            d.line(list(map(tuple,trail)),fill=color,width=5)
        pos = state[t,j,:2]
        rot = Rotation.from_quat(state[t,j,3:7]).as_matrix()[:2,:2]
        corners = np.array([[-1.,-1.],[-1.,1.],[1.,1.],[1.,-1.]])*CELL/2.
        for tile in scene[j]:
            cell = xy(pos+(corners+tile)@rot.T)
            d.polygon(list(map(tuple,cell)),fill=color,outline=MAP,width=1)
        dot(d,xy(pos),7,MAP)
    x,y = xy(z['goal'])
    dot(d,(x,y),s*.020,MAP,9)
    dot(d,(x,y),s*.020,INK,4)
    d.line((x-12,y,x+12,y),fill=INK,width=4)
    d.line((x,y-12,x,y+12),fill=INK,width=4)
    if t<len(z['phase']) and z['phase'][t] in (1,2,3):
        p = xy(z['tcp'][t,:2])
        dot(d,p,17,MAP)
        dot(d,p,13,BLUE)
    d.line((32,2*h-29,32+.100*s,2*h-29),fill=SUB,width=4)
    label(d,34+.100*s+10,2*h-29,'50 mm',30,SUB,2)
    return canvas.resize((w,h),Image.Resampling.LANCZOS)


def stage(z,t):
    if t>=len(z['phase']):
        return 'Complete'
    return 'Forward motion' if z['phase'][t]==2 else STAGES[int(z['phase'][t])]


def status(a,t):
    z = a['z']
    k = min(len(z['actions'])-1,int(np.searchsorted(z['ticks'],t,side='right')-1))
    if t>=len(z['phase']):
        error,drift = (s[-1] for s in a['curves'])
        if drift>20.:
            return 'Both limits missed' if error>10. else 'Drift above 20 mm'
        return 'Goal outside 10 mm' if error>10. else 'Joint pass'
    if t>=z['ticks'][-1]:
        return 'Final approach check'
    return ('Probe' if k==0 else f'Push {k+1}')+'   /   '+stage(z,t)


def metric(d,x,y,w,name,value,cap,color):
    label(d,x,y,name,20,SUB,1)
    label(d,x+w,y,f'{value:.2f} mm',25,color,2,'rm')
    d.rounded_rectangle((x,y+24,x+w,y+32),4,fill=EDGE)
    length = min(1.,value/(cap*2))*w
    if length>1.:
        d.rounded_rectangle((x,y+24,x+length,y+32),4,fill=color)
    d.line((x+w/2,y+19,x+w/2,y+38),fill=INK,width=3)
    label(d,x,y+56,f'Limit {cap} mm',17,SUB)
    label(d,x+w,y+56,'Inside' if value<=cap else 'Outside',17,GREEN if value<=cap else RED,1,'rm')


def arm_panel(image,a,t,x,tag,color,scene,scale):
    d = ImageDraw.Draw(image)
    z = a['z']
    now = min(t,len(z['phase']))
    d.rounded_rectangle((x,141,x+895,702),19,fill=PANEL)
    label(d,x+21,176,tag,26,color,1)
    label(d,x+873,176,status(a,now),23,INK,1,'rm')
    image.paste(overhead(a,now,scene,scale),(x+21,208))
    rgb,stamp,kind,_ = camera(z,now)
    image.paste(Image.fromarray(rgb).resize((316,178),Image.Resampling.LANCZOS),(x+557,208))
    name = 'Object pixels' if kind=='Visual feedback' else 'Overhead RGB'
    if kind=='Visual feedback' and not rgb.any():
        name = 'No object pixels'
    label(d,x+557,409,name,18,INK,1)
    label(d,x+873,409,f'{stamp/HZ:.3f} s',18,SUB,2,'rm')
    label(d,x+557,448,'Measured motion',19,SUB,1)
    for j,(key,col) in enumerate((('Target',GOLD),('Tool',BLUE),('Neighbors',RED),('Goal',INK))):
        y = 484+j//2*36
        left = x+564+174*(j%2)
        dot(d,(left,y),7,col,2 if key=='Goal' else 0)
        if key=='Neighbors':
            dot(d,(left+17,y),7,GREEN)
        label(d,left+(34 if key=='Neighbors' else 16),y,key,18,INK)
    d.line((x+21,560,x+873,560),fill=EDGE,width=2)
    error,peak = (s[now] for s in a['curves'])
    metric(d,x+21,599,397,'Goal error',error,10,GOLD)
    metric(d,x+471,599,402,'Peak drift',peak,20,RED if peak>20. else MINT)


def current_push(z,t):
    return min(len(z['actions'])-1,int(np.searchsorted(z['ticks'],t,side='right')-1))


def requests(d,a,t):
    """A signed impulse display of requested offsets at each visual update."""
    z = a['z']
    k = current_push(z,t)
    lo,hi = map(int,z['ticks'][k:k+2])
    start = lo+int(np.flatnonzero(z['phase'][lo:hi]==2)[0])
    span = round((z['actions'][k,4]+.16)*HZ)
    end = int(z['actions'][k,4]*HZ)
    samples = [e for e in a['rows'][k] if e['global_tick']<=t]
    xpos = lambda dt: 433+1405*dt/span
    d.rounded_rectangle((50,725,1870,1019),18,fill=PANEL)
    prefix = 'V148   /   Push '+str(k+1)
    label(d,72,759,prefix+'   /   Visual corrections',25,INK,1)
    label(d,1842,759,'Requested change at each exposure   ·   mm',20,SUB,1,'rm')
    d.rectangle((xpos(end),800,xpos(span),975),fill=GRID)
    for r,(field,name,color) in enumerate((('base_trim_mm','V141 brake',BLUE),
                                          ('early_trim_mm','V147 extra brake',MINT),
                                          ('lateral_mm','V146 left (+)',PINK))):
        y = 839+r*60
        label(d,72,y-9,name,21,color,1)
        value = samples[-1][field] if samples else None
        label(d,392,y-9,'—' if value is None else f'{value:+.2f}',24,INK,2,'rm')
        d.line((xpos(0),y,xpos(span),y),fill=EDGE,width=2)
        for event in samples:
            x = xpos(event['tick'])
            height = event[field]*(12. if r==2 else 3.25)
            d.line((x,y,x,y-height),fill=color,width=5)
            dot(d,(x,y-height),5,color)
    cursor = xpos(max(0,min(span,t-start)))
    d.line((cursor,800,cursor,980),fill=SUB,width=2)
    for offset,name,align in ((0,'Forward push','lm'),(end,'Lift','mm'),(span,'Release','rm')):
        label(d,xpos(offset),996,name,17,SUB,1,align)
    if not samples:
        message = 'Shared probe' if not k else 'Waiting for the first exposure'
        label(d,1100,866,message,21,SUB,1,'mm')
    else:
        last = samples[-1]
        peak = last.get('early_peak_mm',0.)
        pos = f"V147 peak estimate   {peak:.2f} mm"
        label(d,1080,760,pos,19,GOLD if peak>=19.25 else SUB,1,'rm')


def comparison(items,scene,scale,key,entry,t):
    image = Image.new('RGB',SIZE,BG)
    d = ImageDraw.Draw(image)
    a,b = items
    t1 = min(t,len(b['z']['phase']))
    title = dict(gain='A layout recovered by V148',loss='A layout lost by V148',
                 early='Braking before the push ends',lateral='Correcting lateral drift')[key]
    name = f"{entry['split'].title()} {entry['case']:03d}"
    header(d,title,f'{name}     /     {t/HZ:.3f} s')
    arm_panel(image,a,t,50,'V144',BLUE,scene,scale)
    arm_panel(image,b,t,975,'V148',MINT,scene,scale)
    requests(d,b,t1)
    if t==entry['tick']:
        msg = dict(early=f"Early guard shortens the request by {entry['early_trim_mm']:.2f} mm.",
                   lateral=f"Steering adds {entry['lateral_mm']:+.2f} mm along the left axis.",
                   gain='Watch the last V148 push and the two goal errors.',
                   loss='Compare the goal error and peak drift at the finish.')[key]
        label(d,50,1048,f'Focus at tick {t}     /     '+msg,21,MINT,1)
        rate = 'PAUSED'
    else:
        label(d,50,1048,'Measured pose replay   ·   Last overhead exposure   ·   Shorter runs hold the final state',19,SUB)
        rate = ('END' if t>=max(len(item['z']['phase']) for item in items)
                else '0.25×' if entry['tick']-96<=t<entry['tick']+72 else '1×')
    label(d,1870,1048,f'240 Hz     /     {rate}',20,INK,2,'rm')
    return image


def studio(items,t):
    image = Image.new('RGB',SIZE,BG)
    d = ImageDraw.Draw(image)
    header(d,'Four scenes, one controller',f'V148     /     {t/HZ:.3f} s')
    for index,a in enumerate(items):
        x,y = 50+925*(index%2),137+440*(index//2)
        z = a['z']
        now = min(t,len(z['phase']))
        j = int(np.searchsorted(z['studio_ticks'],now,side='right')-1)
        d.rounded_rectangle((x,y,x+895,y+416),17,fill=PANEL)
        with Image.open(a['paths'][j]) as src:
            if src.size!=(960,540):
                raise ValueError('Unexpected studio resolution')
            image.paste(src.convert('RGB').resize((664,374),Image.Resampling.LANCZOS),(x+20,y+21))
        dx = x+704
        k = current_push(z,now)
        done = now>=len(z['phase'])
        text = ('Joint pass' if outcome(z)['success'] else 'Failed') if done else 'Push '+str(k+1)
        if not done and now>=z['ticks'][-1]:
            text = 'Final check'
        color = RED if text=='Failed' else MINT
        label(d,dx,y+40,a['log']['split'].title()+' 000',26,INK,1)
        label(d,dx,y+83,text,24,color,1)
        label(d,dx,y+115,stage(z,now),18,SUB)
        for n,(curve,name,limit) in enumerate(zip(a['curves'],('Goal error','Peak drift'),(10,20))):
            pos = y+172+n*92
            label(d,dx,pos,name,19,SUB,1)
            exceeded = curve[now]>limit and (n==1 or done)
            label(d,dx,pos+36,f'{curve[now]:.2f} mm',24,RED if exceeded else INK,2)
        event = feedback(a['rows'],k,now)
        count = sum(e['global_tick']<=now and e['early_trim_mm']>EPS
                    for rows in a['rows'] for e in rows)
        msg = f'Early trims   {count}'
        if event and event['latched'] and now<len(z['phase']) and z['phase'][now] in (2,3):
            msg = 'Brake engaged'
        label(d,dx,y+370,msg,20,GOLD if count or msg=='Brake engaged' else SUB,1)
    label(d,50,1041,'Isaac Sim studio captures   ·   First layout of each family   ·   Shorter runs hold the last image',20,SUB)
    label(d,1870,1041,'Goal ≤ 10 mm     /     Drift ≤ 20 mm',20,INK,1,'rm')
    return image


def encode(out,key,entry,ticks,draw,ffmpeg):
    mp4,png = (out/f'film-{key}.{ext}' for ext in ('mp4','png'))
    if mp4.exists() or png.exists():
        raise FileExistsError(mp4)
    cmd = [ffmpeg,'-n','-loglevel','error','-filter_threads','1','-f','rawvideo','-pix_fmt','rgb24',
           '-s','1920x1080','-r',str(entry['fps']),'-threads','1','-i','-','-an','-c:v','libx264',
           '-preset','veryfast','-threads:v','1','-pix_fmt','yuv420p','-crf','16',
           '-movflags','+faststart',str(mp4)]
    previous = None
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
        for i,t in enumerate(ticks):
            if t!=previous:
                frame = draw(t)
                buf = frame.tobytes()
                previous = t
            if i==entry['poster_index']:
                frame.save(png)
            encoder.stdin.write(buf)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Failed to encode '+key)
    entry.update(mp4_sha256=digest(mp4),png_sha256=digest(png))
    print(key,len(ticks),'frames',mp4.stat().st_size,'bytes',flush=True)


def clock(entry,ticks,poster,fps,items):
    entry.update(fps=fps,poster_index=poster,frame_count=len(ticks),
                 source_sha256=[a['hashes'] for a in items],
                 timeline_sha256=hashlib.sha256(np.array(ticks,dtype='<i4').tobytes()).hexdigest())


def build(root,selection,out=None,ffmpeg='ffmpeg'):
    films = {}
    for key in KINDS:
        entry = films[key] = selection[key].copy()
        items = pair(root,entry)
        scene = robot.arm_layout(entry['split'])
        scale = bounds(items)
        last = max(len(i['z']['phase']) for i in items)
        ticks,poster = timeline(last,entry['tick'])
        clock(entry,ticks,poster,30,items)
        if out is not None:
            encode(out,key,entry,ticks,lambda t:comparison(items,scene,scale,key,entry,t),ffmpeg)
    items = [trajectory(root,s,0,'full') for s in FAMILIES]
    last = max(len(a['z']['phase']) for a in items)
    ticks = list(range(0,last,16))+[last]*45
    entry = films['studio'] = dict(panels=[dict(split=s,case=0,**outcome(a['z'])) for s,a in zip(FAMILIES,items)])
    probe = [a['z']['phase'][:int(a['z']['ticks'][1])] for a in items]
    def mid_push(i):
        values = [np.flatnonzero(p==2) for p in probe]
        return (sum(int(ticks[i] in v) for v in values),-sum(abs(np.mean(v)-ticks[i]) for v in values))
    poster = max(range(len(ticks)),key=mid_push)
    clock(entry,ticks,poster,15,items)
    if out is not None:
        for a,s in zip(items,FAMILIES):
            paths = sorted((root/'paired'/s/'frames').glob('*.jpg'))
            if any(p.name!=f'{i:05d}.jpg' for i,p in enumerate(paths)):
                raise ValueError('Studio frames out of order')
            check(a['log'],a['z'],paths)
            a['paths'] = paths
        encode(out,'studio',entry,ticks,lambda t:studio(items,t),ffmpeg)
    return dict(films=films)


def verify(folder,report,ffmpeg,site=None):
    saved = read(folder/'film-index.json')
    for key,entry in report['films'].items():
        for ext in ('mp4','png'):
            asset = folder/f'film-{key}.{ext}'
            sha = digest(asset)
            if site and digest(site/f'v148-{key}.{ext}')!=sha:
                raise ValueError('Site copy differs for '+key)
            entry[ext+'_sha256'] = sha
        with Image.open(folder/f'film-{key}.png') as poster:
            if poster.size!=SIZE:
                raise ValueError('Invalid poster')
            poster.verify()
        proc = subprocess.run([ffmpeg,'-nostdin','-v','error','-xerror','-threads','1','-i',
                               str(folder/f'film-{key}.mp4'),'-progress','pipe:1','-f','null','-'],
                              stdout=subprocess.PIPE,check=True,text=True)
        count = [int(line.split('=')[1]) for line in proc.stdout.splitlines() if line.startswith('frame=')]
        if not count or count[-1]!=entry['frame_count']:
            raise ValueError('Decoded length differs for '+key)
    if report!=saved:
        raise ValueError('Film index differs from measured trials or encoded assets')
    print('Validated all five films, sources and timelines')


def publish(out,root,site):
    copies = [(out/'film-index.json',root/'film-index.json')]
    for key in (*KINDS,'studio'):
        for ext in ('png','mp4'):
            src = out/f'film-{key}.{ext}'
            copies.extend(((src,root/src.name),(src,site/f'v148-{key}.{ext}')))
    if any(dest.exists() for _,dest in copies):
        raise FileExistsError('Release files already exist')
    for src,dest in copies:
        with src.open('rb') as source,dest.open('xb') as target:
            shutil.copyfileobj(source,target)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--ffmpeg',default='ffmpeg')
    p.add_argument('--out',type=Path)
    options = p.add_mutually_exclusive_group()
    for mode in ('select','publish','verify'):
        options.add_argument('--'+mode,action='store_true')
    args = p.parse_args()
    root = args.root.resolve()
    if args.publish and (root!=ROOT or args.out):
        p.error('Publishing requires the project reference folder and no output override')
    selected = select(collect(root))
    if args.select:
        print(json.dumps(selected,indent=2))
        return
    if args.verify:
        verify(args.out or root,build(root,selected),args.ffmpeg,WEB if root==ROOT and not args.out else None)
        return
    if not args.publish and not args.out:
        p.error('Choose a fresh --out folder')
    if args.publish and (root/'film-index.json').exists():
        raise FileExistsError('Published films already exist')
    with TemporaryDirectory() as temp:
        out = args.out or Path(temp)
        if args.out:
            out.mkdir(parents=True,exist_ok=False)
        report = build(root,selected,out,args.ffmpeg)
        (out/'film-index.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',
                                           encoding='utf8',newline='\n')
        verify(out,report,args.ffmpeg)
        if args.publish:
            publish(out,root,WEB)


if __name__=='__main__':
    main()
