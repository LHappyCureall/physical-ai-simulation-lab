"""Preserve the link between a display sample and the depth used for control."""
import base64
from io import BytesIO
from unittest import TestCase
import zlib

import numpy as np
from PIL import Image

from tools.descent_site import pack_frame


class TestExposure(TestCase):
    def test_recover_millimetres_and_shape(self):
        depth = np.linspace(.4,.825,360*640).reshape(360,640).astype('f4')
        color = np.zeros((*depth.shape,3),dtype='u1')
        jpeg,bits = pack_frame(color,depth)
        with Image.open(BytesIO(base64.b64decode(jpeg))) as img:
            self.assertEqual(img.size,(640,360))
        raw = np.frombuffer(zlib.decompress(base64.b64decode(bits)),dtype='<u2').reshape(360,640)
        np.testing.assert_allclose(raw/1000.,depth,atol=.000501,rtol=0.)

    def test_reject_invalid_distance_and_misalignment(self):
        depth = np.ones((360,640))
        image = np.zeros((360,640,3),dtype='u1')
        with self.assertRaises(ValueError):
            pack_frame(image,depth[1:])
        for v in (np.nan,np.inf,0.,-.1,80.):
            depth[8,8] = v
            with self.assertRaises(ValueError):
                pack_frame(image,depth)
