"""Supplementary, post-evaluation brake recovery study using the frozen V176 planner."""
from spatial_franka import main
from regain_lab.robot import FAMILIES

if __name__=='__main__':
    raise SystemExit(main(modes=('full',),runner='tools.regain_priority',splits=FAMILIES,
                          description=__doc__,model_help='V112 checkpoint'))
