"""A temporary one-scene challenge with synthetic, entirely blank input images."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scene_lab import challenge, evaluate
from scene_lab.protocol import FOCAL, HEIGHT, SHAPE, WIDTH, layout, names, views


def write_fixture(folder):
    """Use public camera poses and six tiny test cubes, no recorded assets."""
    folder.mkdir(parents=True)
    T = []
    for eye, target, up in views():
        forward = np.subtract(target, eye)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
        pose[:3, 3] = eye
        T.append(pose)
    K = np.array([[FOCAL, 0, WIDTH/2], [0, FOCAL, HEIGHT/2], [0, 0, 1]])
    for key, cameras in (("input", T[:7]), ("held", T[7:])):
        shape = (len(cameras), HEIGHT, WIDTH)
        np.savez_compressed(folder/(key+".npz"), T=cameras, K=K,
                            depth=np.full(shape, 65535, np.uint16),
                            rgb=np.zeros(shape+(3,), np.uint8))
    specs = layout("dev", 0)
    for item in specs:
        item["parts"] = [dict(axis=None, center=[0., 0., .024], size=[.048]*3)]
    (folder/"oracle.json").write_text(json.dumps(specs), encoding="utf-8")
    return evaluate.voxelize(specs) > 0


class ChallengeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_isolation_and_grade(self):
        source, inputs, submission, dest = [self.root/name for name in
                                            ("source", "inputs", "submission", "graded")]
        scene = names("dev")[0]
        synthetic = write_fixture(source/scene)

        def invoke(*args):
            with patch("sys.argv", ["challenge", *map(str, args), "dev"]):
                challenge.main()

        with patch.object(challenge, "names", return_value=[scene]), contextlib.redirect_stdout(io.StringIO()):
            invoke("prepare", source, inputs)
            self.assertEqual([p for p in inputs.rglob("*") if p.is_file()], [inputs/scene/"input.npz"])
            self.assertEqual((inputs/scene/"input.npz").read_bytes(), (source/scene/"input.npz").read_bytes())
            invoke("baseline", inputs, submission)
            path = submission/(scene+".npz")
            self.assertEqual(list(submission.iterdir()), [path])
            self.assertFalse(challenge.load_candidate(path).any())

            # Substitute a nonempty synthetic fixture. The grader must use
            # that array and recompute the blank one-view result independently.
            np.savez_compressed(path, occupancy=np.asfortranarray(synthetic))
            invoke("grade", source, submission, dest)
        summary = json.loads((dest/"summary.json").read_text())
        self.assertEqual(summary["one"]["volume_iou"], 0.)
        self.assertEqual(summary["multi"]["volume_iou"], 1.)
        self.assertEqual(summary["matches"], 6)
        self.assertEqual(len(json.loads((dest/scene/"objects.json").read_text())), 6)
        metrics = json.loads((dest/scene/"metrics.json").read_text())
        self.assertEqual(sorted(metrics["assignment"]), list(range(6)))
        with np.load(dest/scene/"volumes.npz", allow_pickle=False) as arrays:
            self.assertFalse(arrays["one"].any())
            for key in ("multi", "truth"):
                np.testing.assert_array_equal(arrays[key], np.packbits(synthetic))

    def test_reject_malformed_or_partial_split_before_scoring(self):
        source, submission, dest = [self.root/k for k in ("source", "submission", "graded")]
        submission.mkdir()
        for name in names("dev"):
            (source/name).mkdir(parents=True)
            (source/name/"input.npz").touch()  # must never reach the scoring code
        first, second = names("dev")[:2]
        np.savez_compressed(submission/(first+".npz"), occupancy=np.zeros(SHAPE, bool))
        with self.assertRaisesRegex(FileNotFoundError, second):
            challenge.grade(source, submission, dest, "dev")
        path = submission/(second+".npz")
        path.write_bytes(b"not an archive")
        with self.assertRaisesRegex(ValueError, second):
            challenge.grade(source, submission, dest, "dev")
        for payload in (dict(wrong=np.zeros(1)), dict(occupancy=np.zeros(SHAPE, np.uint8)),
                        dict(occupancy=np.ones((2, 3, 4), bool)),
                        dict(occupancy=np.array([None], dtype=object)),
                        dict(occupancy=np.zeros(SHAPE, bool), one=np.zeros(1))):
            np.savez_compressed(path, **payload)
            with self.assertRaisesRegex(ValueError, second):
                challenge.grade(source, submission, dest, "dev")
        self.assertFalse(dest.exists())

    def test_never_reuse_a_solver_directory(self):
        source, dest = self.root/"source", self.root/"solver"
        dest.mkdir()
        for name in names("dev"):
            (source/name).mkdir(parents=True)
            (source/name/"input.npz").touch()
        with self.assertRaises(FileExistsError):
            challenge.prepare(source, dest, "dev")
