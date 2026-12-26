"""Execute both first commands when replacing a checkpoint changes the winner."""
from spatial_franka import main

if __name__ == '__main__':
    raise SystemExit(main(modes=('contrast',), runner='bound_lab.contrast',
                          splits=('low', 'high', 'west', 'east'),
                          description=__doc__, model_help='V81 travel weights'))
