"""V173. Reobserve the next decision after each V172 brake. No new physical outcome."""
from argparse import ArgumentParser
import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from pulse_lab import robot
from reach_lab import contact
from unified_lab.arm_score import _scan
from . import topup,runout


def audit(publish=False):
    fit = runout.ROOT/'fit.json'
    out = runout.ROOT/'proposals.json'
    report = read(fit)
    index = robot.ROOT/'scores/sources.json'
    if digest(index)!=report['sources']['pulse/scores/sources.json']:
        raise ValueError('Modified history manifest')
    sources = read(index)
    data = []
    for r in report['historical']['events']:
        j,s,i = r['push'],r['split'],r['case']
        folder = robot.ROOT/'paired'/s
        log = folder/f'full-{i:03d}.json'
        trace = log.with_suffix('.npz')
        for p in (log,trace):
            if digest(p)!=sources[p.relative_to(robot.ROOT).as_posix()]:
                raise ValueError('Modified history')
        record = read(log)
        if not record['events'][j-1][-1]['stop_latched']:
            raise ValueError('Expected active brake')
        result = dict(split=s,case=i,push=j,request=r['request'],confirmed=False,commands=[])
        if j<5 and j<len(record['plans']) and r['request']:
            tiles = _scan(folder/'scan.npz',read(folder/'manifest.json')['scan_sha256'])[2]
            with np.load(trace,allow_pickle=False) as z:
                x,goal = z['observed'],z['goal']
            mu = record['plans'][j-1]['estimated_friction']
            geom = contact.frame(x[j],tiles)
            fields = ('request','supported','xy_mm','confidence','amount_mm')
            event = dict(stop_latched=True,runout173={k:r[k] for k in fields})
            result.update(topup.propose(x[j],x[0],goal,mu,geom,event))
        data.append(result)
    result = dict(source=digest(fit),rows=data,requests=sum(r['request'] for r in data),
                  confirmed=sum(r['confirmed'] for r in data),
                  feasible=sum(bool(r['commands']) for r in data))
    if publish:
        if out.exists():
            raise FileExistsError(out)
        save(out,result)
    else:
        compare(result,read(out),'V173 geometric recovery')
    print({k:v for k,v in result.items() if k!='rows'})


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
