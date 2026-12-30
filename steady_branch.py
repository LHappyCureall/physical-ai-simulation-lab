"""Replay high-friction V152 contacts forked before either push two or push three."""
import os
import sys
from spatial_franka import main

if __name__=='__main__':
    os.environ['STEADY_FORK'] = sys.argv.pop(1)
    raise SystemExit(main(modes=('pair',),runner='steady_lab.branches',splits=('high',),
                          description=__doc__,model_help='V112 checkpoint'))
