"""Compare CPU and CUDA on actual V71 screening batches, including the host transfer."""
from argparse import ArgumentParser
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import torch
from budget_lab.branch import advance
from object_lab.score import save
from pose_lab.audit import read,compare
from reach_lab import contact
from unified_lab.arm_score import _scan
from . import robot,library,search


def batches():
    cache = dict(device='cpu',strokes=library.load())
    for stage in robot.ADAPT:
        _,splits,_ = robot.protocol(stage)
        for split,(_,count,*_) in splits.items():
            folder = robot.ROOT/stage/split
            layout = _scan(folder/'scan.npz',read(folder/'manifest.json')['scan_sha256'])[2]
            for i in range(count):
                stem = folder/f'explore-{i:03d}'
                plans = read(stem.with_suffix('.json'))['plans']
                with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
                    states,goal = z['observed'],z['goal']
                for k,p in enumerate(plans[1:],1):
                    advance(cache,plans[k-1],k-1)
                    if 'horizon' not in p:
                        continue
                    h = p['horizon']
                    strategy = search.Strategy(states[k],states[0],goal,layout,5-k,'explore',p['estimated_friction'])
                    with patch.object(search,'screen',wraps=search.screen) as observed:
                        strategy.initial(contact.frame(states[k],layout),cache,h['cap'])
                    args = observed.call_args.args[:-1]
                    if len(args[2])!=h['screened'] or strategy.stats['kept']!=h['kept']:
                        raise ValueError('Mismatch with physical run')
                    yield args


def audit(publish):
    path = robot.ROOT/'screen_check.json'
    if publish and path.exists():
        raise FileExistsError(path)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for timing parity on the same host')
    rows = list(batches())
    times = dict(cpu=[],cuda=[])
    for device in times:
        for args in rows[:8]:
            search.screen(*args,device)
    max_error,order_changes = 0.,0
    for j,args in enumerate(rows):
        outputs = {}
        for turn in range(6):
            for device in (('cpu','cuda') if (turn+j)%2 else ('cuda','cpu')):
                start = perf_counter_ns()
                rank = search.screen(*args,device)
                times[device].append((perf_counter_ns()-start)/1.e6)
                outputs[device] = rank
        a,b = outputs['cpu'],outputs['cuda']
        np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0.)
        max_error = max(max_error,float(np.max(abs(a-b))))
        order_changes += int(not np.array_equal(np.argsort(a,kind='stable'),np.argsort(b,kind='stable')))
    evidence = dict(batches=len(rows),proposals=sum(len(args[2]) for args in rows),
                    max_batch=max(len(args[2]) for args in rows),repeats=6,changed_orders=order_changes)
    result = dict(evidence=evidence,max_error=max_error,torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(0),times_ms={key:dict(n=len(x),
                  median=float(np.median(x)),p95=float(np.percentile(x,95))) for key,x in times.items()})
    if publish:
        save(path,result)
    else:
        compare(evidence,read(path)['evidence'],'CPU/CUDA candidate ordering')
    print(result)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    torch.set_num_threads(1)
    audit(**vars(cli.parse_args()))
