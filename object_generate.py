"""Record V17 probe and rollout dynamics with Isaac Sim CPU PhysX and no renderer."""
import argparse
import os
import re
from pathlib import Path
import sys
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='New output directory')
    parser.add_argument('--splits', nargs='+', required=True)
    parser.add_argument('--batch-size', type=int, default=48, help='Arenas per scene')
    parser.add_argument('--reidentified', type=Path, help='V21 source directory for probe-only replay')
    parser.add_argument('--smoke', action='store_true', help='First three worlds in each split')
    args = parser.parse_args()
    if any(not re.fullmatch(r'[a-zA-Z0-9_-]+', item) for item in args.splits):
        parser.error('Invalid split name')
    if len(set(args.splits)) != len(args.splits) or not 1 <= args.batch_size <= 128:
        parser.error('Use distinct splits and 1 to 128 arenas per batch')
    source = args.reidentified.resolve() if args.reidentified else None
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.argv = sys.argv[:1]
    os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
    app = None
    try:
        from isaacsim import AppFramework
        root = Path(os.environ['ISAAC_PATH'])
        app = AppFramework('ObjectLab', [
            '--no-window', '--portable', '--portable-root', str(out/'kit'),
            '--ext-folder', str(root/'extscache'), '--ext-folder', str(root/'exts'),
            '--enable', 'omni.kit.loop-isaac', '--enable', 'omni.physx', '--enable', 'omni.physx.tensors',
            '--/app/exts/registryEnabled=false', '--/app/renderer/enabled=false',
            '--/app/settings/persistent=false', '--/app/fastShutdown=true',
            '--/plugins/carb.tasking.plugin/threadCount=4',
            '--/plugins/omni.tbb.globalcontrol/maxThreadCount=4',
        ])
        from object_lab.physx import generate
        generate(out, args.splits, args.batch_size, args.smoke, reidentified=source)
        (out/'complete.txt').write_text('OK\n', encoding='utf8')
    except BaseException:
        (out/'failed.txt').write_text(traceback.format_exc(), encoding='utf8')
        traceback.print_exc()
        raise
    finally:
        if app is not None:
            app.close()


if __name__ == '__main__':
    main()
