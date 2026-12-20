"""V49 Franka active exploration followed by an independent frozen forecast test."""
import os

from spatial_franka import main


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    raise SystemExit(main(modes=('explore','test'),studio='test',runner='discovery_lab.arm',
                          description=__doc__,model_help='Frozen V46 checkpoint'))
