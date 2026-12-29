"""Isolated simulation-only clearance scan at the historical V124 High 001 approach."""
from spatial_franka import main

if __name__ == '__main__':
    raise SystemExit(main(modes=('scan',), studio='scan', runner='descent_lab.boundary',
                          splits=('high',), description=__doc__, model_help='Frozen proposal weights'))
