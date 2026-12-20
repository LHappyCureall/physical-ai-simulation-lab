"""V52. Matched V46 and event-conditioned MPC in Isaac Sim."""
import os
import sys
from spatial_franka import main


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    block = 'paired'
    if '--ablate' in sys.argv[1:]:
        block = 'ablate'
        sys.argv.remove('--ablate')
    os.environ['CONTINUAL_BLOCK'] = block
    from continual_lab.robot import protocol
    raise SystemExit(main(modes=protocol(block)[0],studio='full',runner='continual_lab.arm',
                          description=__doc__,model_help='V51 weights.npz'))
