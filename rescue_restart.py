"""Try a short recovery from archived V108 safety stops."""
from spatial_franka import main


if __name__=='__main__':
    raise SystemExit(main(modes=('retry',),runner='rescue_lab.restart',
                          splits=('low','high','west','east'),description=__doc__,
                          model_help='Frozen V108 model for all other commands'))
