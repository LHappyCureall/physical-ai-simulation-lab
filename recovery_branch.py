"""V87. Perturb the last action before an early stop on V84 training layouts."""
import os
from spatial_franka import main


if __name__=='__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    raise SystemExit(main(modes=('factual','alternative'),studio='alternative',
                          runner='recovery_lab.branch',splits=('low','high','west','east'),
                          description=__doc__,model_help='Frozen V84 controller weights'))
