"""Run an isolated preflight experiment on an archived, verified contact."""
import sys
from spatial_franka import main


if __name__=='__main__':
    sys.exit(main(modes=('observe',),studio='observe',runner='descent_lab.recovery',
                  description=__doc__,splits=('low',),model_help='Frozen V112 proposal weights'))
