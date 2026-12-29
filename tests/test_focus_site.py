"""The public dual-camera viewer retains camera identity and measured depths."""
import base64
import unittest
import zlib

import numpy as np

from tools.focus_site import cameras, pack_frame


class FocusSite(unittest.TestCase):
    def test_valid_depth_and_missing_returns(self):
        for shape in ((360,640),(320,512)):
            c = np.zeros((*shape,3),np.uint8)
            d = np.full(shape,.5998)
            d[0,:5] = [np.nan,np.inf,0.,-3.,70.]
            jpeg,packed = pack_frame(c,d)
            self.assertTrue(base64.b64decode(jpeg).startswith(b'\xff\xd8'))
            mm = np.frombuffer(zlib.decompress(base64.b64decode(packed)),dtype='<u2').reshape(shape)
            self.assertFalse(mm[0,:5].any())
            self.assertTrue(np.all(mm[1:]==600))
            self.assertRaises(ValueError,pack_frame,c,d[:,:-1])
            self.assertRaises(ValueError,pack_frame,c,np.zeros(shape))

    def test_same_tick_retrieval(self):
        z = dict(pre_ticks=np.array([6,16]),pre_rgb=np.zeros((2,360,640,3),np.uint8),
                 pre_depth=np.ones((2,360,640)),aux_ticks=[16,20],
                 aux_rgb=np.zeros((2,320,512,3),np.uint8),aux_depth=np.ones((2,320,512)))
        images = []
        views = [dict(tick=6,requested=False),dict(tick=16,requested=True)]
        info = cameras(z,views,images)
        self.assertEqual([r['frame'] for r in info],[0,1])
        self.assertIsNone(images[0][1])
        self.assertIsNotNone(images[1][1])
        z['aux_ticks'][0] = 15
        self.assertRaises(ValueError,cameras,z,views,[])
        self.assertRaises(ValueError,cameras,z,views[::-1],[])
