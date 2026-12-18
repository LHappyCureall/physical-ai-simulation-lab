"""Geometry and mass checks independent of Isaac Sim."""
import itertools
import math
import unittest
from xml.etree import ElementTree as ET

from asset_lab.catalog import DEFAULTS, generate, parse_brief


class CatalogTests(unittest.TestCase):
    def test_briefs(self):
        self.assertEqual(parse_brief("crate depth=0.66 mass=4"), generate("crate", depth=.66, mass=4))
        for brief in ("", "bed", "crate 2", "crate x=1", "crate mass=nan", "shelving width=inf",
                      "crate depth=-2", "worktable mass=2 mass=4", "crate width=3.1", "crate mass=0"):
            with self.subTest(brief=brief), self.assertRaises(ValueError):
                parse_brief(brief)

    def test_bounds_and_overlaps(self):
        for kind in DEFAULTS:
            for dims in itertools.product((.15, 3.), repeat=3):
                a = generate(kind, *dims)
                self.assertTrue(all(min(b.size) > 0 for b in a.boxes))
                for j, dim in enumerate(dims):
                    lo = min(b.center[j]-b.size[j]/2 for b in a.boxes)
                    hi = max(b.center[j]+b.size[j]/2 for b in a.boxes)
                    self.assertAlmostEqual(lo, 0 if j == 2 else -dim/2)
                    self.assertAlmostEqual(hi-lo, dim)
                for p, q in itertools.combinations(a.boxes, 2):
                    self.assertTrue(any(abs(p.center[j]-q.center[j]) + 1e-12 >=
                                        (p.size[j]+q.size[j])/2 for j in range(3)))

    def test_moments_by_volume_quadrature(self):
        # Two Gauss nodes per axis integrate all second moments exactly.
        for kind in DEFAULTS:
            a = generate(kind)
            nodes = []
            for box in a.boxes:
                for signs in itertools.product((-1, 1), repeat=3):
                    p = [x+s*h/math.sqrt(12) for x, h, s in zip(box.center, box.size, signs)]
                    nodes.append((p, math.prod(box.size)/8))
            total = sum(v for _, v in nodes)
            for i in range(3):
                self.assertAlmostEqual(sum(p[i]*v for p, v in nodes)/total, a.com[i])
                j, k = (i+1)%3, (i+2)%3
                diag = sum(((p[j]-a.com[j])**2 + (p[k]-a.com[k])**2)*v for p, v in nodes)
                cross = sum((p[j]-a.com[j]) * (p[k]-a.com[k])*v for p, v in nodes)
                self.assertAlmostEqual(a.mass * diag / total, a.inertia[i])
                self.assertAlmostEqual(cross, 0.)

    def test_same_physical_asset(self):
        for kind in DEFAULTS:
            a = generate(kind, height=.68, mass=12)
            usd, root = a.usda(), ET.fromstring(a.urdf())
            self.assertEqual(usd.count("PhysicsCollisionAPI"), len(a.boxes))
            self.assertIn("float physics:mass = 12\n", usd)
            self.assertEqual(root.find("./link/inertial/mass").get("value"), "12")
            for tag in ("visual", "collision"):
                children = root.findall("link/"+tag)
                self.assertEqual(len(children), len(a.boxes))
                for box, element in zip(a.boxes, children):
                    self.assertIn(f'def Cube "{box.name}"', usd)
                    for key, value, expected in [
                        ("translate", element.find("origin").get("xyz"), box.center),
                        ("scale", element.find("geometry/box").get("size"), box.size),
                    ]:
                        self.assertIn("xformOp:"+key+" = ("+value.replace(" ", ", ")+")", usd)
                        for n, x in zip(value.split(), expected):
                            self.assertAlmostEqual(float(n), x)
