"""Probe the predicted upper travel limit under four matched open-loop strokes."""
from spatial_franka import main


if __name__ == '__main__':
    raise SystemExit(main(modes=('sweep',), runner='drive_lab.sweep',
                          splits=('low', 'high', 'west', 'east'),
                          description=__doc__, model_help='V77 travel weights'))
