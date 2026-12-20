"""Run the seven offline physics labs, or one lesson with its own options."""
import argparse
import math
from lessons import probe, rgbd, rotation, krylov, adjoint, mpc, trials

LABS = (probe, rgbd, rotation, krylov, adjoint, mpc, trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="number", metavar="1..7")
    for i, module in enumerate(LABS, 1):
        sub = subs.add_parser(str(i), help=module.__doc__, description=module.__doc__)
        module.configure(sub)
    selection = parser.parse_args()
    numbers = [int(selection.number)] if selection.number else range(1, 8)
    for number in numbers:
        module = LABS[number-1]
        args = selection if selection.number else parser.parse_args([str(number)])
        if any(isinstance(x, float) and not math.isfinite(x) for x in vars(args).values()):
            parser.error("Numeric options must be finite")
        print(f"\n[{number}/7] {module.__doc__}")
        try:
            module.run(args)
        except ValueError as issue:
            parser.error(str(issue))
    unit = "lab" if len(numbers) == 1 else "labs"
    print(f"\nPASS  {len(numbers)}/{len(numbers)} {unit}")


if __name__ == "__main__":
    main()
