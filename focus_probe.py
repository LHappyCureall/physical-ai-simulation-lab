"""Repeat historical probes and observe the next approach from two angles in Isaac Sim."""
from spatial_franka import main

if __name__=='__main__':
    raise SystemExit(main(modes=('probe',),runner='focus_lab.probes',
                          description=__doc__,splits=('low','high','west','east')))
