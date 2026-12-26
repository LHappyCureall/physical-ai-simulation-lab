"""Smoke-test the automatically selected policy in Isaac Sim on one development layout."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess

from recovery_lab import robot
from recovery_lab.promotion import active


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--sim',required=True,type=Path)
    parser.add_argument('--split',choices=robot.FAMILIES,default='low')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    selected = active()
    print('Deploying',selected,flush=True)
    launcher = Path(__file__).resolve().with_name('recovery_franka.py')
    subprocess.run([str(args.sim.resolve(strict=True)),'-B','-u',str(launcher),'gate',
                    '--split',args.split,'--modes',selected,'--count','1','--renders','6',
                    '--out',str(args.out.resolve()),'--model',str(robot.MODEL)],check=True)
    if (args.out/'complete.txt').read_text().strip()!='OK':
        raise RuntimeError('Incomplete selected-policy run')


if __name__=='__main__':
    main()
