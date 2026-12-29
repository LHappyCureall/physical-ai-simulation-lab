"""Clock alignment for V128 full-controller studio recordings."""
from unittest import TestCase

import numpy as np

from tools import descent_video as studio


class Studio(TestCase):
    def test_replacement_waits_until_paddle_is_parked(self):
        checks = [dict(index=2,tick=180,retreat=True,next=3),
                  dict(index=3,tick=608,retreat=False,next=3)]
        p = dict(descent128=dict(proposed=2,checks=checks))
        self.assertEqual(studio.approach(p,179),(2,'Awaiting RGB-D',None))
        self.assertEqual(studio.approach(p,407),(2,'Retreat to park',checks[0]))
        self.assertEqual(studio.approach(p,408),(3,'Check replacement',checks[0]))
        self.assertEqual(studio.approach(p,608),(3,'Descent accepted',checks[1]))

    def test_show_latest_real_observation_between_camera_frames(self):
        z = dict(ticks=[0,330],rgb=[1,4],pre_ticks=[200],pre_rgb=[2],
                 pre_pose=np.zeros((1,3,7)),servo_ticks=[280],servo_rgb=[3],
                 servo_pose=np.zeros((1,3,7)),servo_delta=np.zeros((1,2)))
        self.assertEqual([studio.camera(z,t)[0] for t in [199,200,279,280,329,330]],[1,2,2,3,3,4])

    def test_ending_with_a_withdrawal_requires_one_more_camera_frame(self):
        command = [.5,.0,.56,.0,.45]
        log = dict(actions=[command],plans=[dict(commands=[command]),
                   dict(commands=[],descent128=dict(proposed=0,selected=None,rows=[dict(blocked=False)],
                        checks=[dict(index=0,tick=300,retreat=True,next=None)]))])
        z = dict(ticks=[0,100],actions=[command],phase=np.ones(530),state=np.zeros(531),
                 hz=240,studio_ticks=np.arange(0,531,16),pre_rgb=[2],pre_pose=[0],pre_ticks=[300])
        frames = list(z['studio_ticks'])
        studio.check(log,z,frames)
        with self.assertRaisesRegex(ValueError,'clock'):
            studio.check(log,z,frames[:-1])
        with self.assertRaisesRegex(ValueError,'stream'):
            studio.check(log,dict(z,pre_rgb=[]),frames)
