"""Reconstruct the original cold start and probe before replaying the second stroke."""
from spatial_franka import main

if __name__=='__main__':
    raise SystemExit(main(modes=('prefix',),runner='repeat_lab.prefix',
                         splits=('low','high','west','east'),description=__doc__,
                         model_help='V112 model path for compatibility, no inference'))
