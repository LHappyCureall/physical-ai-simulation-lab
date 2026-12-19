"""Film a previously scored sequence with the same Panda joint controller.

Use the standard Kit launcher. --model points to a sequence-NNN.npz recording.
This separate replay never contributes a trial to the success counts.
"""
from spatial_franka import main


def run(args):
    from pathlib import Path
    import hashlib
    import json
    import os
    import numpy as np
    from object_lab.arm import PropertyBench
    from pose_lab.arm import FPS, Trace, _save
    from pose_lab.geometry import FLOOR, HEIGHT
    from sequence_lab.robot import arm_layout, protocol
    from sequence_lab.score import _outcome

    src = args.model
    meta = json.loads((src.parent/'manifest.json').read_text(encoding='utf8'))
    split = meta['split']
    case = int(src.stem.split('-')[1])
    if src.stem != f'sequence-{case:03d}' or src.stem not in meta['recordings']:
        raise ValueError('Expected a scored sequence-NNN.npz trial')
    initial, goal, props = protocol(meta['block'])[2](split)[case]
    with np.load(src, allow_pickle=False) as original:
        np.testing.assert_allclose(initial, original['initial'], atol=1.e-7)
        np.testing.assert_allclose(goal, original['goal'], atol=1.e-7)
        commands, state, ticks = original['actions'], original['state'], original['ticks']

    scan = np.zeros((3, 7))
    scan[:, 0] = [.385, .52, .655]
    scan[:, 2] = FLOOR+HEIGHT/2+.0001
    scan[:, 6] = 1.
    bench = PropertyBench(args.out, meta['renders'], scan, arm_layout(split), props, True)
    bench.calibrate(scan)
    bench.configure(initial, goal, props)
    trace = Trace(bench, True)
    trace.measure()
    for cmd in commands:
        trace.stroke(cmd)
        trace.measure()
    z = trace.save(args.out/'film.npz', initial, goal)
    np.testing.assert_array_equal(z['ticks'], ticks)
    print('[Film] replay complete', flush=True)
    error = 1000*np.linalg.norm(z['state'][..., :2]-state[..., :2], axis=-1)
    _save(args.out/'film.json', dict(isaac=(Path(os.environ['ISAAC_PATH'])/'VERSION').read_text().strip(),
          original=f"{meta['block']}/{split}/{src.name}", sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
          role='Presentation only, re-executed recorded commands without new planning', fps=FPS,
          max_center_delta_mm=float(error.max()), replay=_outcome(z['state'], ticks, goal),
          original_result=_outcome(state, ticks, goal)))


if __name__ == '__main__':
    raise SystemExit(main(modes=('sequence',), studio='sequence', runner='sequence_demo',
                          description=__doc__, model_help='Path to the scored sequence-NNN.npz'))
