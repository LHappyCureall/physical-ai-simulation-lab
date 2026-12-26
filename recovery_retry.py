"""Physically test one extra search at a recorded stop, within the five-push budget."""
from spatial_franka import main

if __name__ == '__main__':
    raise SystemExit(main(modes=('retry',),runner='recovery_lab.retry',
                          splits=('low','high','west','east'),description=__doc__,
                          model_help='Frozen travel checkpoint'))
