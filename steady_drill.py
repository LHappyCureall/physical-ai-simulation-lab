"""Inject a mistaken promotion in a separate historical high-friction stream."""
from spatial_franka import main

if __name__ == '__main__':
    raise SystemExit(main(modes=('auto',), runner='steady_lab.drill', splits=('high',),
                          description=__doc__, model_help='Frozen V112 proposal weights'))
