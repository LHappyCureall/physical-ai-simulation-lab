"""Run V38 contact sequence search inside Isaac Sim. Optionally pass --confirm or --extended."""
import os
import sys

from spatial_franka import main

if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    block = 'robot'
    for name in ('confirm', 'extended'):
        if '--'+name in sys.argv[1:]:
            if block != 'robot':
                raise SystemExit('Choose just one study')
            block = name
            sys.argv.remove('--'+name)
    os.environ['SEQUENCE_BLOCK'] = block
    from sequence_lab.robot import BLOCKS
    raise SystemExit(main(modes=BLOCKS[block][1], studio='sequence', runner='sequence_lab.arm',
                          description=__doc__, model_help='Frozen V36 checkpoint for paired control'))
