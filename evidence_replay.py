"""Verify the frozen V164 decision logs inside the same Isaac Sim runtime used for capture."""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys
import traceback


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--block',choices=['gate','paired','ablate','smoke'])
    cli.add_argument('--split',choices=['low','high','west','east'])
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    args.root = args.root.resolve(strict=True)
    sys.argv = sys.argv[:1]
    os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
    from evidence_lab import robot
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True,multi_gpu=False,width=512,height=288,
                             renderer='RayTracedLighting',anti_aliasing=0))
    status = 1
    try:
        from evidence_lab.replay import replay
        print(replay(**vars(args)),flush=True)
        status = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)
    return status


if __name__=='__main__':
    raise SystemExit(main())
