"""Additional policy test on post-probe histories. Kept out of the primary score."""
from spatial_franka import main
from choice_lab.robot import FAMILIES

if __name__=='__main__':
    raise SystemExit(main(modes=('full','norl'),runner='choice_lab.direct',splits=FAMILIES,
                          description=__doc__,model_help='V112 checkpoint'))
