"""Negative controls for the offline asset verifier."""
import json
from pathlib import Path
import tempfile
import unittest

from asset_lab.audit import _hashes, _mesh, _trace, audit


ROOT = Path(__file__).resolve().parents[1]/"reference"/"assets"


class AssetAuditTests(unittest.TestCase):
    def test_bad_support_is_rejected(self):
        failed = json.loads((ROOT/"failures"/"oversized_floor.json").read_text(encoding="utf-8"))
        self.assertLess(min(failed["samples"]["pot_z_m"]), -.035)
        with self.assertRaisesRegex(ValueError, "floor support"):
            _trace("pepper", failed)

    def test_mesh_rejects_corrupt_surfaces(self):
        part = dict(name="Sample", vertices=[0., 0., 0., 1., 0., 0., 0., 1., 0.],
                    indices=[0, 1, 2], collider=True, hidden=False, color=[.3, .4, .5])
        self.assertEqual(_mesh([part])["triangles"], 1)
        for key, bad in (("indices", [0, 1, 3]), ("indices", [0, 1, 1]),
                         ("indices", [0., 1., 2.]), ("hidden", True),
                         ("color", [0, 1, 2]), ("vertices", [float("nan")]*9)):
            with self.subTest(field=key, invalid=bad), self.assertRaises(ValueError):
                _mesh([{**part, key: bad}])

    def test_trace_checks_clock_metrics_and_channels(self):
        trace = json.loads((ROOT/"pepper"/"trace.json").read_text(encoding="utf-8"))
        self.assertEqual(_trace("pepper", trace), trace["metrics"])
        with self.assertRaises(ValueError):
            _trace("pepper", {**trace, "time": list(reversed(trace["time"]))})
        with self.assertRaises(ValueError):
            _trace("pepper", {**trace, "samples": {**trace["samples"], "bad": [0.]}})
        wrong = {**trace["metrics"], "travel_mm": 0.}
        with self.assertRaises(AssertionError):
            _trace("pepper", {**trace, "metrics": wrong})

    def test_hash_scope_and_mutation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"pepper").mkdir()
            report = root/"pepper"/"sliding.json"
            report.write_bytes(b"{}")
            (root/"index.html").write_bytes(b"viewer")
            hashes = _hashes(root)
            self.assertEqual(list(hashes), ["pepper/sliding.json"])
            (root/"manifest.json").write_text(json.dumps({"sha256": hashes}), encoding="utf-8")
            report.write_bytes(b"{}\n")
            with self.assertRaisesRegex(ValueError, "pepper/sliding.json"):
                audit(root)
