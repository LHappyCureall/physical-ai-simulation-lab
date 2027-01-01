"""V169. Test just the forward speed cap with each archived request held fixed."""
from spatial_franka import main


if __name__=='__main__':
    raise SystemExit(main(modes=('pair',),runner='pulse_lab.isolate',
                          splits=('low','high','west','east'),description=__doc__,
                          model_help='Frozen V112 checkpoint used by the archived planner'))
