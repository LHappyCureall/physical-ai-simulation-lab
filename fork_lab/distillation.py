"""Post-hoc V67 training ablation. Hold incoming weights and actions fixed in each round."""
from argparse import ArgumentParser

import numpy as np

from . import train as t


def control(publish=False):
    target = t.DEST/'distillation.json'
    if publish and target.exists():
        raise FileExistsError(target)
    source_files = {}
    history,held = t.history(source_files)
    historical,interventions = t.past_pairs(source_files,history)
    outcomes = {}
    for stage in t.STAGES[1:]:
        recorded = t.read(t.DEST/stage/'training.json')
        replay,pairs = history.copy(),historical.copy()
        files,details = source_files.copy(),interventions.copy()
        teacher,fresh = t.continuation(stage,files,replay,pairs,details)
        t.compare(files,recorded['inputs'],'acquisition inputs')
        t.compare(details,recorded['details'],'acquisition decisions')
        replay.extend(r for pair in pairs for r in pair)
        before = t.old.assessment(teacher,held)
        condition = dict(warm_start=details['warm_start'],replay=len(replay),fresh=len(fresh),
                         training_sha256=t.digest(t.DEST/stage/'training.json'))
        for name,enabled in [('retained_objective',True),('without_distillation',False)]:
            model,_ = t.fit(stage,teacher,replay,fresh,pairs,distill=enabled)
            after = t.old.assessment(model,held)
            fitted = t.old.assessment(model,fresh)
            veto = t.old.rollback(before,after)
            if enabled:
                saved = t.learn.load(t.DEST/stage/'candidate.npz')
                for key,x in model.items():
                    np.testing.assert_allclose(x,saved[key],rtol=1.e-5,atol=1.e-7)
                t.compare(veto,recorded['rollback'],'retention decision')
                t.compare(after,recorded['candidate'],'retention score')
            condition[name] = dict(held=after,fitting=fitted,rollback=veto)
            print(stage,name,'retention',*(f'{k}={after[k]:.7f}' for k in t.old.LIMITS),
                  'fitting',f"rmse={fitted['rmse']:.7f}",'veto',veto)
        outcomes[stage] = condition
    if publish:
        t.save(target,outcomes)
    else:
        t.compare(outcomes,t.read(target),'V67 distillation')
    return outcomes


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    control(**vars(cli.parse_args()))
