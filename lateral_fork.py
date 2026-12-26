"""Compare directional and standard commands plus isolated checkpoint changes."""
from spatial_franka import main

if __name__=='__main__':
    raise SystemExit(main(modes=('factual','alternative'),runner='lateral_lab.fork',
                          splits=('low','high','west','east'),description=__doc__,
                          model_help='Frozen V96 model for both continuations'))
