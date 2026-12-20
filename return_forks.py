"""Record reset-and-replay interventions on V46 training failures inside Isaac Sim."""
import os

from spatial_franka import main


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    raise SystemExit(main(modes=('original','alternative'),studio='original',
                          runner='return_lab.fork_arm',description=__doc__,
                          model_help='Frozen V47 branch checkpoint'))
