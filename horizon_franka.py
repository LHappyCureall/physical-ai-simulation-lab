"""V40 joint-driven Franka experiments. Pass --holdout for the locked independent study."""
import os
import sys

from spatial_franka import main

if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    block = 'paired'
    if '--holdout' in sys.argv[1:]:
        block = 'holdout'
        sys.argv.remove('--holdout')
    os.environ['HORIZON_BLOCK'] = block
    if '--reserve' in sys.argv[1:]:
        if block != 'paired':
            raise SystemExit('Choose only one block')
        sys.argv.remove('--reserve')
        block = os.environ['HORIZON_BLOCK'] = 'reserve'
    from horizon_lab.robot import protocol
    studio = 'reserve' if block == 'reserve' else 'full'
    raise SystemExit(main(modes=protocol(block)[0], studio=studio, runner='horizon_lab.arm',
                          description=__doc__, model_help='V39 event-aware critic weights'))
