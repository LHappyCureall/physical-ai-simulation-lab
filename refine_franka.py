"""Collect paired V42 RGB-D servo trials and a separate component study in Isaac Sim."""
import os
import sys

from spatial_franka import main

if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    block = 'paired'
    if '--ablate' in sys.argv[1:]:
        block = 'ablate'
        sys.argv.remove('--ablate')
    os.environ['REFINE_BLOCK'] = block
    from refine_lab.robot import protocol
    raise SystemExit(main(modes=protocol(block)[0], studio='full', runner='refine_lab.arm',
                          description=__doc__, model_help='V41 hard replay residual weights'))
