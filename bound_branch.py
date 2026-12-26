"""V83. Re-execute push four and replan push five at V80 development failures."""
import os
from spatial_franka import main


if __name__=='__main__':
    os.environ['OMP_NUM_THREADS'] = '1'
    raise SystemExit(main(modes=('factual','alternative'),studio='alternative',
                          runner='bound_lab.branch',splits=('low','high','west','east'),
                          description=__doc__,model_help='Frozen V80 controller weights'))
