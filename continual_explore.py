"""Run V50 Franka exploration and a separate V46 validation block."""
import os
from spatial_franka import main


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    raise SystemExit(main(modes=('explore','test'),studio='test',runner='continual_lab.explore_arm',
                          description=__doc__,model_help='Frozen V46 baseline weights'))
