"""Execute a fixed acquisition, qualification or evaluation block in Isaac Sim."""
import os
import sys
from spatial_franka import main


if __name__=='__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    from stage_lab.robot import protocol
    block = sys.argv.pop(1)
    os.environ['STAGE_BLOCK'] = block
    if '--champion' in sys.argv:
        if block!='paired' or '--modes' in sys.argv:
            raise ValueError('Use --champion on a separate single-policy run')
        from stage_lab.promotion import active
        sys.argv.remove('--champion')
        sys.argv.extend(['--modes',active()])
    modes,splits,_ = protocol(block)
    raise SystemExit(main(modes=modes,studio='full',runner='stage_lab.arm',splits=tuple(splits),
                          description=__doc__,model_help='Long-return actor and reachability model .npz for this block'))
