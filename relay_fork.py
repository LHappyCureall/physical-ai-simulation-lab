"""Restore V92 states to compare a reranked command to the original optimizer choice."""
from spatial_franka import main

if __name__=='__main__':
    raise SystemExit(main(modes=('factual','alternative'),runner='relay_lab.fork',
                          splits=('low','high','west','east'),description=__doc__,
                          model_help='Frozen V92 model for both continuations'))
