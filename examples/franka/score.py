"""Score both controllers using only Python's standard library. Run inside the starter ZIP."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import zipfile

TICK = struct.Struct('<6f')


def read(name):
    app = Path(sys.argv[0])
    if app.is_file() and zipfile.is_zipfile(app):
        with zipfile.ZipFile(app) as bundle:
            return bundle.read(name)
    return Path(__file__).with_name(name).read_bytes()


def score(trace, goal):
    """First two coordinates track the target, next four track the two neighbors."""
    if not trace or len(trace) % TICK.size:
        raise ValueError('Truncated motion data')
    x0, y0, a0, b0, c0, d0 = TICK.unpack_from(trace)
    peak = 0.
    for x, y, a, b, c, d in TICK.iter_unpack(trace):
        peak = max(peak, math.hypot(a-a0, b-b0), math.hypot(c-c0, d-d0))
    return 1000*math.hypot(x-goal[0], y-goal[1]), 1000*peak


def percentile95(values):
    ordered = sorted(values)
    i = .95*(len(ordered)-1)
    a = ordered[math.floor(i)]
    return a+(i-math.floor(i))*(ordered[math.ceil(i)]-a)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--goal-mm', type=float, default=10.)
    parser.add_argument('--drift-mm', type=float, default=20.)
    args = parser.parse_args()
    if not all(math.isfinite(x) and x > 0 for x in (args.goal_mm, args.drift_mm)):
        parser.error('Thresholds must be finite and positive')
    original = (args.goal_mm, args.drift_mm) == (10., 20.)
    data = json.loads(read('trials.json'))
    motion = memoryview(read('xy.bin'))
    if hashlib.sha256(motion).hexdigest() != data['motion_sha256']:
        raise ValueError('Motion checksum mismatch')
    print('Official scoring' if original else 'Sensitivity check on fixed recordings')
    print(f'Goal <= {args.goal_mm:g} mm   Drift <= {args.drift_mm:g} mm')
    print('Method   Joint     Hits   Breaches    Search p95')
    start, outcomes = 0, {}
    for name in ('V46', 'V48'):
        passed, hits, breaches, times = set(), 0, 0, []
        group = data['trials'][name]
        if len(group) != 104 or len({r['id'] for r in group}) != 104:
            raise ValueError('Incomplete layout set')
        for row in group:
            end = start+row['ticks']*TICK.size
            error, drift = score(motion[start:end], row['goal'])
            start = end
            times.extend(row['search_ms'])
            hit, breach = error <= args.goal_mm, drift > args.drift_mm
            hits += hit
            breaches += breach
            if hit and not breach:
                passed.add(row['id'])
        p95 = percentile95(times)
        print(f'{name:<8} {len(passed):>3}/104  {hits:>4}   {breaches:>6}       {p95:6.2f} ms')
        outcomes[name] = passed
        if original and [len(passed), hits, breaches, round(p95, 2)] != data['check'][name]:
            raise ValueError('Recomputed values differ from the published table')
    if start != len(motion):
        raise ValueError('Incorrect archive size')
    a,b = outcomes['V46'], outcomes['V48']
    print(f'Both passed {len(a&b)}   V46 only {len(a-b)}   V48 only {len(b-a)}   Neither {104-len(a|b)}')
    if original:
        print('PASS  Recomputed both published rows from all 208 trials.')


if __name__ == '__main__':
    main()
