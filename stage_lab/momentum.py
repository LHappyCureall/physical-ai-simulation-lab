"""Score transient momentum on executed V76 commands using pre-test fits."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from fidelity_lab.native import Verifier
from fork_lab import rotation
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from reach_lab.robot import V33_WEIGHTS
from terminal_lab import planner
from unified_lab.arm_score import _scan
from . import fit,windows,world,robot
from .score_protocol import roster


def refit_controls():
    """Only historical examples participate in the two control fits."""
    data,mask = fit.dataset()
    train = [x[mask] for x in data]
    hold = [x[~mask] for x in data]
    record = read(robot.WORLD.parent/'fit.json')
    nets = {'joint':world.load()}
    if digest(robot.WORLD)!=record['weights']:
        raise ValueError('Wrong joint checkpoint')
    for name,opt in [('no_solver',dict(solver=False)),('no_momentum_loss',dict(momentum=False))]:
        net,_ = fit.fit(train,record['epochs'],**opt)
        compare(fit.report(net,hold,solver=name!='no_solver'),record['scores'][name]['hold'],name)
        nets[name] = net
    return nets


def forecasts(root):
    cache = planner.load_models(robot.TERMINAL)[2]
    cache.update(rotation=rotation.load(),engine=Verifier(V33_WEIGHTS,workers=2))
    rows = []
    try:
        for split in robot.FAMILIES:
            folder = root/'paired'/split
            layout = _scan(folder/'scan.npz',read(folder/'manifest.json')['scan_sha256'])[2]
            for s,i in roster('paired'):
                if split==s:
                    for j,row in enumerate(windows.examples(folder/f'full-{i:03d}',layout,cache)):
                        rows.append(dict(**row,split=s,case=i,push=j+2))
    finally:
        cache['engine'].close()
    return rows


@torch.no_grad()
def measure(rows,nets):
    def tensor(name):
        return torch.as_tensor(np.asarray([row[name] for row in rows]),dtype=torch.double)
    x = [tensor(k) for k in ('obs','commands','guide','props','tiles','count')]
    target = tensor('momentum')
    q = torch.nn.functional.normalize(tensor('actual')[:,:,0,3:],dim=-1)
    truth = target.numpy()*1000
    groups = {}
    for name,net in nets.items():
        output = net(*x,solver=name!='no_solver')
        spin = output[:,:,7:].numpy()*1000
        angle = torch.rad2deg(2*torch.acos(world.dot(q,output[:,:,2:6]).abs().clamp(max=1))).numpy()
        groups[name] = {'spin':spin,'angle':angle,'error':np.linalg.norm(spin-truth,axis=-1)}
    summary = {}
    for h in range(4):
        mask = tensor('h').numpy()>h
        summary[str(h+1)] = dict(n=int(mask.sum()),
            **{name:dict(momentum_error=float(g['error'][mask,h].mean()),
                         rotation_deg=float(g['angle'][mask,h].mean()))
               for name,g in groups.items()} if mask.any() else {})
    records = []
    for i,row in enumerate(rows):
        h = row['h']
        records.append(dict(split=row['split'],case=row['case'],push=row['push'],
            measured=truth[i,:h].tolist(),**{k:g['spin'][i,:h].tolist() for k,g in groups.items()}))
    return summary,records


def audit(root,publish):
    dest = root/'momentum.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    nets = refit_controls()
    summary,records = measure(forecasts(root),nets)
    report = read(root/'rollout.json')['paired']['full']['all']
    for h,value in summary.items():
        if value['n']!=report[h]['windows']:
            raise ValueError('Inconsistent window count')
        if value['n']:
            np.testing.assert_allclose(value['joint']['rotation_deg'],report[h]['rotation_deg']['after'],
                                       atol=1.e-4,rtol=0)
    result = dict(training=digest(robot.WORLD.parent/'fit.json'),rollout=digest(root/'rollout.json'),
                  units='0.001 kg m^2/s',summary=summary,records=records)
    if publish:
        save(dest,result)
    else:
        compare(result,read(dest),'momentum replay')
    print(summary['4'])


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
