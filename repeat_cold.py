"""V145: issue a captured joint tape after a full PhysX restart."""
from spatial_franka import main

if __name__=='__main__':
    raise SystemExit(main(modes=('cold',),runner='repeat_lab.cold',
                         splits=('low','high','west','east'),description=__doc__,
                         model_help='V112 model path for compatibility, no inference'))
