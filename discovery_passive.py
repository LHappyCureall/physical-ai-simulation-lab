"""Run the V49 data-collection ablation. Only V46 chooses the pushes."""
import os

from spatial_franka import main


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    raise SystemExit(main(modes=('passive',),studio='passive',runner='discovery_lab.arm',
                          description=__doc__,model_help='Frozen V46 checkpoint'))
