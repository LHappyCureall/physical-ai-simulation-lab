"""Run all lessons from a clean ZIP extraction and check the numerical claims."""
import hashlib
import math
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

from tutorials.lessons import adjoint, krylov, mpc, probe, rgbd, rotation, trials

ROOT = Path(__file__).resolve().parents[1]
COURSE = ROOT/"tutorials"
ARCHIVE = COURSE/"labs.zip"


def command(folder, *args):
    # No site packages or PYTHONPATH. A fresh process per command checks imports.
    result = subprocess.run([sys.executable, "-E", "-S", "-B", *args],
                            cwd=folder, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise AssertionError(f"{args} failed\n{result.stdout}\n{result.stderr}")
    return result.stdout


class NumericalExercises(unittest.TestCase):
    def test_slider_observability(self):
        times = [i/60 for i in range(1, 19)]
        values = [probe.distance(t, .25, .2, probe.FORCE) for t in times]
        with self.assertRaises(ValueError):
            probe.identify(times[:3], values[:3])
        mass, mu = probe.identify(times, values)
        self.assertAlmostEqual(mass, .25)
        self.assertAlmostEqual(mu, .2)
        self.assertAlmostEqual(probe.distance(3., mass, mu, probe.command(.35, mass, mu)), .35)

    def test_camera_carving_is_monotone_and_checks_the_cavity(self):
        solid = rgbd.shape()
        frames = [(cam, rgbd.render(solid, cam)) for cam in rgbd.CAMERAS]
        previous = set(rgbd.GRID)
        depths = []
        for i in range(1, 6):
            estimate = rgbd.carve(frames[:i])
            self.assertTrue(solid <= estimate <= previous)
            previous = estimate
            depths.append(rgbd.drop(estimate))
        self.assertEqual(previous, solid)
        self.assertEqual(depths[-2:], [1, 7])
        self.assertEqual(rgbd.unproject(164, 117, 500, 500, 160, 120), (4., -3., 500))

    def test_impulse_invariants_at_different_center_heights(self):
        a = rotation.Body(.25, .00023, -.01, .7)
        b = rotation.Body(.21, .00028, .02, -.15)
        before = rotation.invariants([a, b])
        self.assertGreater(rotation.contact(a, b, .004, .35), 0.)
        after = rotation.invariants([a, b])
        for j in (0, 1):
            self.assertAlmostEqual(after[j], before[j])
        self.assertLess(after[2], before[2])
        self.assertEqual(rotation.contact(a, b, .004, .35), 0.)
        self.assertEqual(rotation.chain(0., 1.)[0][1].spin, 0.)

    def test_hessian_action_and_block_preconditioner(self):
        u, rows = krylov.problem()
        solutions = [krylov.solve(u, rows, p) for p in ("identity", "diagonal", "block")]
        x, active, _, work = solutions[-1]
        self.assertLess(work, solutions[0][-1])
        for candidate, _, _, _ in solutions:
            g = krylov.evaluate(candidate, u, rows)[1]
            self.assertLess(krylov.norm(g), 1.e-9)
            self.assertLess(krylov.norm(krylov.add(x, candidate, -1.)), 1.e-8)
        v = [math.sin(i) for i in range(len(u))]
        hv = krylov.hessian(active, v)
        self.assertGreaterEqual(krylov.dot(v, hv), krylov.dot(v, v))
        step = 1.e-7
        a, b = [krylov.evaluate(krylov.add(x, v, s), u, rows)[1] for s in (step, -step)]
        for hi, lo, exact in zip(a, b, hv):
            self.assertAlmostEqual((hi-lo)/(2*step), exact, delta=1.e-5)

    def test_one_adjoint_checks_two_parameters(self):
        loss, rows = adjoint.compare(.65, 1.e-4)
        for _, grad, fd, same in rows:
            self.assertTrue(same)
            self.assertAlmostEqual(grad, fd, delta=1.e-7)
        self.assertLess(adjoint.objective(.65-rows[0][1])[0], loss)
        self.assertFalse(adjoint.compare(.65, 1.)[1][0][-1])

    def test_swept_distance_and_replanning(self):
        self.assertEqual(mpc.clearance((30., 9., 9.), (80., 9., 9.)), 0.)
        self.assertFalse(mpc.execute(.8, False)[-1])
        moves, error, drift, ok = mpc.execute(.8, True)
        self.assertTrue(ok)
        self.assertEqual(moves[0], "clear")
        self.assertAlmostEqual(error, 4.)
        self.assertAlmostEqual(drift, 12.8)
        alternate = mpc.execute(.8, True, locked=True)
        self.assertNotIn("clear", alternate[0])
        self.assertTrue(alternate[-1])

    def test_physics_trace_and_matched_decisions(self):
        summary, sample = trials.load()
        self.assertEqual(sample["peak_tick"], 2256)
        self.assertAlmostEqual(sample["peak_mm"], 20.2, places=2)
        totals, pairs = trials.audit(summary["layouts"], 20.)
        self.assertEqual(pairs, (26, 20, 7, 51))
        self.assertEqual((totals["V46"][0], totals["V48"][0]), (46, 33))
        self.assertAlmostEqual(trials.exact_p(20, 7), .0192, places=4)
        self.assertEqual(trials.exact_p(0, 0), 1.)
        self.assertEqual(trials.audit(summary["layouts"], 17.)[0]["V46"][:2], (30, 31))
        self.assertEqual(trials.audit(summary["layouts"], 21.)[0]["V48"][0], 34)
        with self.assertRaises(ValueError):
            trials.record(b"bad", (0., 0.))


class OfflineBundle(unittest.TestCase):
    def test_repository_export(self):
        self.assertIn("PASS", command(COURSE, "build.py", "--check"))
        with ZipFile(ARCHIVE) as z:
            self.assertEqual(z.read("LICENSE").decode(), (ROOT/"LICENSE").read_text(encoding="utf-8"))
            self.assertIn("outside the MIT grant", z.read("REUSE.md").decode())
            for name in z.namelist():
                self.assertNotIn("..", name.split("/"))
                self.assertFalse(name.startswith(("/", "\\")))

    def test_extract_and_run_every_documented_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shutil.copyfile(ARCHIVE, folder/"labs.zip")
            output = command(folder, "labs.zip")
            self.assertIn("PASS  7/7 labs", output)
            command(folder, "-m", "zipfile", "-e", "labs.zip", "labs")
            extracted = folder/"labs"
            self.assertEqual(command(extracted, "lab.py"), output)
            used = set()
            for page in sorted(extracted.glob("0?-*.md")):
                text = page.read_text(encoding="utf-8")
                cli = re.findall(r"^python lab\.py ([1-7].*)$", text, flags=re.MULTILINE)
                self.assertGreaterEqual(len(cli), 2)
                for args in cli:
                    call = shlex.split(args)
                    self.assertEqual(int(call[0]), int(page.name[:2]))
                    used.add(call[0])
                    self.assertIn("PASS  1/1 lab", command(extracted, "lab.py", *call))
            self.assertEqual(used, set("1234567"))
            command(extracted, "build.py")
            self.assertIn("PASS", command(extracted, "build.py", "--check"))
            self.assertEqual(command(extracted, "labs.zip"), output)
            with ZipFile(extracted/"labs.zip") as a, ZipFile(ARCHIVE) as b:
                self.assertEqual(a.namelist(), b.namelist())
                self.assertTrue(all(hashlib.sha256(a.read(n)).digest() == hashlib.sha256(b.read(n)).digest()
                                    for n in b.namelist()))


if __name__ == "__main__":
    unittest.main()
