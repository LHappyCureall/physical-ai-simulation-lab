"""V145 historical action tape test with no planner in the repeat loop."""
from spatial_franka import main

if __name__=='__main__':
    raise SystemExit(main(modes=('tape',),runner='repeat_lab.tapes',
                         splits=('low','high','west','east'),description=__doc__,
                         model_help='V112 model path for compatibility, no inference'))
