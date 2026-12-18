"""Verify orientation, size and edge continuity of greedy collision meshes."""

import ast
import contextlib
import io
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scene_lab.protocol import ORIGIN, PITCH, SHAPE
from scene_lab.surface import load_grid, main, surface


class SurfaceTests(unittest.TestCase):
    def check_mesh(self, grid):
        origin = np.array([-.13, .09, .17])
        pitch = .008
        vertices, faces = surface(grid, origin, pitch)
        self.assertEqual(vertices.dtype, np.float32)
        self.assertEqual(faces.dtype, np.int32)
        self.assertEqual(len(np.unique(vertices, axis=0)), len(vertices))
        self.assertTrue((faces >= 0).all() and (faces < len(vertices)).all())
        a, b, c = vertices[faces].astype(float).transpose(1, 0, 2)
        normal = np.cross(b-a, c-a)
        twice_area = np.linalg.norm(normal, axis=1)
        self.assertTrue((twice_area > 0).all())
        volume = (a*normal).sum()/6
        self.assertAlmostEqual(volume, grid.sum()*pitch**3, delta=1e-9)
        padded = np.pad(grid, 1)
        exposed = sum(np.count_nonzero(np.diff(padded, axis=k)) for k in range(3))
        self.assertAlmostEqual(twice_area.sum()/2, exposed*pitch**2, delta=1e-7)

        # Just behind each outward-facing centroid there is material, and just
        # in front there is air. This also checks faces on enclosed voids.
        center = ((a+b+c)/3-origin)/pitch
        offset = .125*normal/twice_area[:, None]
        for point, occupied in ((center-offset, True), (center+offset, False)):
            index = tuple((1+np.floor(point).astype(int)).T)
            self.assertTrue(np.all(padded[index] == occupied))

        # Every directed edge must be paired with its reverse, including at
        # seams where two short rectangles meet a single long rectangle.
        edges = np.column_stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()))
        self.assertCountEqual(map(tuple, edges), map(tuple, edges[:, ::-1]))
        return len(vertices), len(faces)

    def test_single_cuboid_and_inner_void(self):
        g = np.ones((13, 8, 11), bool)
        self.assertEqual(self.check_mesh(g), (8, 12))
        g[1:-1, 2:-1, 3:-2] = False
        self.assertEqual(self.check_mesh(g), (16, 24))

    def test_steps_cavities_and_disconnected_cells(self):
        g = np.zeros((14, 10, 11), bool)
        g[:9, :9, :2] = True
        g[:4, 2:7, :6] = True
        g[1:3, 3:6, 1:6] = False
        g[12, 9, 10] = True
        self.check_mesh(g)
        self.check_mesh(np.random.default_rng(51).random((8, 5, 6)) > .54)

    def test_empty_and_invalid(self):
        v, t = surface(np.zeros((2, 3, 4), bool), (0, 0, 0), .01)
        self.assertEqual(v.shape, (0, 3))
        self.assertEqual(t.shape, (0, 3))
        for grid in (np.zeros((2, 4), bool), np.ones((2, 3, 4), int)):
            with self.assertRaises(ValueError):
                surface(grid, (0, 0, 0), .01)
        with self.assertRaises(ValueError):
            surface(np.ones((2, 3, 4), bool), (0, 0, 0), 0.)

    def test_packed_cli_and_static_usd(self):
        g = np.zeros(SHAPE, bool)
        g[12:17, 35:49, :9] = True
        expected_vertices, expected_faces = surface(g, ORIGIN, PITCH)
        with TemporaryDirectory() as tmp:
            packed, dest = Path(tmp)/"volumes.npz", Path(tmp)/"scene.usda"
            np.savez_compressed(packed, multi=np.packbits(g), one=np.packbits(~g))
            np.testing.assert_array_equal(load_grid(packed, "one"), ~g)
            command = ["surface", str(packed), str(dest), "--mode", "multi"]
            with patch("sys.argv", command), contextlib.redirect_stdout(io.StringIO()):
                main()
            text = dest.read_text(encoding="utf-8")
        for token in ('#usda 1.0', 'def Mesh "Scene"', 'PhysicsCollisionAPI',
                      'PhysicsMeshCollisionAPI', 'physics:approximation = "none"',
                      'subdivisionScheme = "none"', 'upAxis = "Z"', 'metersPerUnit = 1'):
            self.assertIn(token, text)
        self.assertNotIn("PhysicsRigidBodyAPI", text)

        def values(key):
            array = re.search(key + r" = (\[[^\]]*\])", text).group(1)
            return np.array(ast.literal_eval(array))

        np.testing.assert_array_equal(values("points").astype(np.float32), expected_vertices)
        np.testing.assert_array_equal(values("faceVertexIndices"), expected_faces.ravel())
        np.testing.assert_array_equal(values("faceVertexCounts"), np.full(len(expected_faces), 3))
