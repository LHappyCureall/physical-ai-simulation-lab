"""V61. Revisit all eight V60 descent-contact layouts with fresh paired first strokes."""
import os
from spatial_franka import main


if __name__=='__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    from clearance_lab.stress import CASES, MODES
    raise SystemExit(main(modes=MODES, runner='clearance_lab.stress', splits=tuple(CASES),
                          description=__doc__, model_help='Frozen V60 weights.npz'))
