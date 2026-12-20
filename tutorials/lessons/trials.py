"""Audit paired Franka trials"""
import hashlib
import json
import math
import pkgutil
import struct

TICK = struct.Struct("<6f")
METHODS = ("V46", "V48")


def record(trace, goal):
    """Reduce a full tick stream to final error, peak drift and terminal drift."""
    if not trace or len(trace) % TICK.size:
        raise ValueError("Missing or partial physics tick")
    initial = TICK.unpack_from(trace)
    peak, index = 0., 0
    for i, xy in enumerate(TICK.iter_unpack(trace)):
        if not all(map(math.isfinite, xy)):
            raise ValueError("Nonfinite coordinate")
        drift = max(math.dist(xy[j:j+2], initial[j:j+2]) for j in (2, 4))
        if drift > peak:
            peak, index = drift, i
    return {"goal_mm": 1000*math.dist(xy[:2], goal), "peak_mm": 1000*peak,
            "last_mm": 1000*drift, "peak_tick": index}


def p95(values):
    ordered = sorted(values)
    t = .95*(len(values)-1)
    a, b = ordered[math.floor(t)], ordered[math.ceil(t)]
    return a+(b-a)*(t-math.floor(t))


def exact_p(a, b):
    """Two-sided paired sign test conditional on discordant layouts."""
    n = a+b
    return min(1., 2*sum(math.comb(n, k) for k in range(min(a, b)+1))/(2**n))


def load():
    summary = json.loads(pkgutil.get_data(__package__, "data/trials.json"))
    capture = pkgutil.get_data(__package__, "data/low-000.bin")
    if hashlib.sha256(capture).hexdigest() != summary["example_sha256"]:
        raise ValueError("Low 000 checksum failed")
    row = record(capture, summary["example_goal_m"])
    expected = summary["layouts"]["low-000"]["V48"]
    for field, value in row.items():
        if not math.isclose(value, expected[field], abs_tol=1.e-8):
            raise ValueError(f"Low 000 mismatch in {field}")
    return summary, row


def audit(layouts, limit):
    if len(layouts) != 104 or any(set(pair) != set(METHODS) for pair in layouts.values()):
        raise ValueError("Expected 104 complete layout pairs")
    passed, totals = {}, {}
    for method in METHODS:
        rows = {key: pair[method] for key, pair in layouts.items()}
        hits = {key for key, r in rows.items() if r["goal_mm"] <= 10.}
        passed[method] = {key for key in hits if rows[key]["peak_mm"] <= limit}
        last_only = sum(rows[key]["last_mm"] <= limit for key in hits)
        times = [v for row in rows.values() for v in row["search_ms"]]
        totals[method] = (len(passed[method]), last_only, p95(times))
    a, b = passed["V46"], passed["V48"]
    return totals, (len(a & b), len(a-b), len(b-a), len(layouts)-len(a | b))


def configure(parser):
    parser.add_argument("--drift-mm", type=float, default=20., help="Neighbor limit for a sensitivity check")


def run(args):
    if args.drift_mm <= 0:
        raise ValueError("Drift limit must be positive")
    summary, row = load()
    totals, counts = audit(summary["layouts"], args.drift_mm)
    print(f"Low 000 V48   target {row['goal_mm']:.2f} mm   peak {row['peak_mm']:.2f} mm "
          f"at tick {row['peak_tick']}   last {row['last_mm']:.2f} mm")
    if args.drift_mm != 20.:
        print(f"Sensitivity only   drift limit {args.drift_mm:g} mm")
    for name, (count, last, timing) in totals.items():
        print(f"{name}   joint {count}/104   endpoint-only {last}/104   recorded search p95 {timing:.2f} ms")
        if args.drift_mm == 20. and [count, round(timing, 2)] != summary["reference"][name]:
            raise ValueError(f"{name} disagrees with the published row")
    both, a, b, neither = counts
    print(f"Both {both}   V46 only {a}   V48 only {b}   neither {neither}   exact p {exact_p(a,b):.4f}")
