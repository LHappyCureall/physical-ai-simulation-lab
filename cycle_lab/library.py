"""Transport real fourth-push strokes to new goal frames, then rescan contact access."""
from argparse import ArgumentParser
import numpy as np
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from reach_lab import contact
from . import robot


def context(s,origin,goal,mu):
    delta = goal-s[0,:2]
    radius = max(1.e-6,np.linalg.norm(delta))
    front = delta/radius
    side = np.array([-front[1],front[0]])
    d = s[1:,:2]-s[0,:2]
    v = d[np.linalg.norm(d,axis=1).argmin()]
    drift = np.linalg.norm(s[1:,:2]-origin[1:,:2],axis=1).max()
    return np.array([radius/.035,(v@front)/.08,(v@side)/.06,drift/.014,mu/.17]),np.arctan2(*front[::-1])


def build(publish=False):
    folder = robot.ROOT/'branches'
    src = folder/'returns.json'
    records,files = [],{}
    for c in read(src)['cases']:
        split,num = c['split'],c['case']
        for tag,other in [('factual','alternative'),('alternative','factual')]:
            if c[tag]['body'] or c[tag]['breach']:
                continue
            stem = folder/split/f'{tag}-{num:03d}'
            a = read(stem.with_suffix('.json'))['plans'][3]
            for ext in ('.json','.npz'):
                path = stem.with_suffix(ext)
                files[path.relative_to(folder).as_posix()] = digest(path)
            with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
                u,s = z['actions'][3],z['observed'][3]
                np.testing.assert_array_equal(a['commands'][0],u)
                x,angle = context(s,z['observed'][0],z['goal'],a['estimated_friction'])
            vec = u[2:4]-u[:2]
            turn = np.arctan2(*vec[::-1])-angle
            lateral = (u[:2]-s[0,:2])@np.array([-vec[1],vec[0]])/np.linalg.norm(vec)
            ratio = (np.linalg.norm(vec)-.023)/(.035*x[0])
            value = c[tag]['realized']
            records.append([*x,np.arctan2(np.sin(turn),np.cos(turn)),lateral,ratio,
                            value,value-c[other]['realized']])
    data = np.asarray(records)
    if not np.isfinite(data).all() or len(data)<5:
        raise ValueError('Insufficient branch records')
    dst = robot.LIBRARY
    log = dst.with_suffix('.json')
    if publish:
        if dst.exists() or log.exists():
            raise FileExistsError(dst)
        np.savez_compressed(dst,strokes=data)
        save(log,dict(source=digest(src),files=files,examples=len(data),weights=digest(dst)))
    else:
        compare(read(log),dict(source=digest(src),files=files,examples=len(data),weights=digest(dst)),'strokes')
        np.testing.assert_allclose(data,load(),atol=1.e-10,rtol=0.)
    print(len(data),'target-first examples')


def load():
    with np.load(robot.LIBRARY,allow_pickle=False) as z:
        return z['strokes']


def propose(bank,s,origin,goal,mu,geometry,last):
    x,heading = context(s,origin,goal,mu)
    distance = np.linalg.norm(bank[:,:5]-x,axis=-1)
    order = np.argsort(distance-.4*bank[:,8]-.35*bank[:,9],kind='stable')
    turn,lever,ratio = bank[order,5:8].T
    ratio = ratio.clip(.92 if last else .40,1.24)
    drive = ratio*x[0]*.035+.003*last
    u,ok = contact.rays(geometry,s[0,:2],heading+turn,lever,drive)
    return u[ok & contact.screen(geometry,u,.006)][:8]


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    build(**vars(cli.parse_args()))
