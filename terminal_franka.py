"""Matched V46 and terminal policy executions in Isaac Sim."""
import os
import sys
from spatial_franka import main


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    block = 'paired'
    for name in ('qualify','ablate'):
        if '--'+name in sys.argv[1:]:
            block = name
            sys.argv.remove('--'+name)
    os.environ['TERMINAL_BLOCK'] = block
    from terminal_lab.robot import protocol
    if '--champion' in sys.argv[1:]:
        from terminal_lab.promotion import active
        if '--modes' in sys.argv or block!='paired':
            raise ValueError('Use --champion alone for a single-policy replay')
        sys.argv.remove('--champion')
        sys.argv.extend(['--modes',active()])
    raise SystemExit(main(modes=protocol(block)[0],studio='full',runner='terminal_lab.arm',
                          description=__doc__,model_help='V55 weights.npz'))
