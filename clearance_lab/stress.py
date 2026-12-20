"""A selected-case intervention on the V60 opener only. Keep Kit imports in run()."""
from pathlib import Path
import os
from time import perf_counter


CASES = {'low':(0,), 'high':(5,24), 'west':(2,3,6,7,23)}
MODES = ('plain','guarded')


def schedule(split):
    """Alternate which controller runs first over the eight fixed pairs."""
    roster = [(s,i) for s,ids in CASES.items() for i in ids]
    return [(i,m) for j,(s,i) in enumerate(roster) if s==split
            for m in (MODES[::-1] if j%2 else MODES)]


def plan(observed,goal,remaining,models,inferred,mode,history):
    """Give V60 its usual five-stroke context, then end the trial after the opener."""
    from budget_lab import planner,robot
    from .probe import safe_probe

    if remaining!=1 or history or mode not in MODES:
        raise ValueError('Only the first action of a fresh V60 reset is eligible')
    choice = planner.plan(observed,goal,robot.BUDGET,models,inferred,'full',[])
    if mode=='guarded':
        choice = safe_probe(choice,observed,goal,inferred,models[0][0][0])
    if choice['requested_hz']!=0. or len(choice['commands'])>1:
        raise ValueError('Unexpected V60 opening policy')
    return choice


def run(args):
    import numpy as np
    from budget_lab import planner,robot
    from object_lab.arm import PropertyBench
    from object_lab.observations import digest
    from pose_lab.arm import PHASE,_save
    from pose_lab.geometry import FLOOR,HEIGHT
    from probe_push.franka_ik import joint_names
    from probe_push.franka_scene import HZ
    from recursive_lab.robot import V22_WEIGHTS
    from refine_lab.arm import episode
    from .probe import MARGIN

    if (args.studio or args.count is not None or tuple(args.modes)!=MODES
            or args.renders!=6 or digest(args.model)!=digest(robot.MODEL)):
        raise ValueError('Use the complete two-arm stress protocol with V60 weights and six renders')
    split = args.split
    _,spec,source = robot.protocol('paired')
    rows = source(split)
    models = planner.load_models(args.model)
    scan = np.zeros((3,7))
    scan[:,0] = [.385,.52,.655]
    scan[:,2] = FLOOR+HEIGHT/2+.0001
    scan[:,6] = 1.
    # Build from V60 index zero even in families whose first stress case is later.
    # PropertyBench scales each subsequent inertia from this nominal body.
    bench = PropertyBench(args.out,args.renders,scan,robot.arm_layout(split),rows[0][2],False)
    scan_sha = bench.calibrate(scan)

    def timed(*inputs):
        start = perf_counter()
        result = plan(*inputs)
        result['planning_ms'] = (perf_counter()-start)*1000
        return result

    names = []
    for i,mode in schedule(split):
        names.append(episode(bench,args.out,split,i,mode,*rows[i],models,plan=timed,budget=1,
                             select_servo=lambda *_: None))
    report = dict(isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
                  block='stress',split=split,seed=spec[split][0],cases=list(CASES[split]),
                  modes=args.modes,recordings=names,shape_ids=list(spec[split][3]),
                  source='V60 paired descent contacts',model_sha256=digest(args.model),
                  v22_sha256=digest(V22_WEIGHTS),scan_sha256=scan_sha,margin_mm=1000*MARGIN,
                  base_mass_kg=bench.nominal_mass.ravel()[bench.order_bodies].tolist(),
                  base_inertia_kg_m2=bench.nominal_inertia[bench.order_bodies].tolist(),
                  phases=PHASE,joints=joint_names,hz=HZ,renders=args.renders,
                  stroke_budget=1,controller_budget=robot.BUDGET,
                  feedback='Fresh RGB-D reset observation. Open-loop probe and settled RGB-D observation.',
                  impulses='Pair and hand normal impulse magnitudes in N s, tick t advances state t to t+1')
    _save(args.out/'manifest.json',report)
