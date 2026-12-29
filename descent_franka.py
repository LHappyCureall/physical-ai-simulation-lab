"""Execute a V128 paired or ablation block in Isaac Sim."""
import os
import sys
from spatial_franka import main


if __name__=='__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    from descent_lab.robot import protocol
    block = sys.argv.pop(1)
    os.environ['DESCENT_BLOCK'] = block
    if block =='checkpoints':
        modes,splits=('stay','swap'),('low','high','west','east')
    else:
        modes,splits,_ = protocol(block)
    raise SystemExit(main(modes=modes,studio='full',runner={'checkpoints':'descent_lab.checkpoint'}.get(block,'descent_lab.arm'),splits=tuple(splits),
                          description=__doc__,model_help='Frozen V112 second-push generator file'))
