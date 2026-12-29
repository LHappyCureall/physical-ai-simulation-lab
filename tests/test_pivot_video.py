import unittest
import numpy as np

from tools.pivot_video import components,poster,proposed


class ControlFilm(unittest.TestCase):
    def test_projection_in_reset_frame(self):
        positions = np.array([[[0.,0.]],[[.003,.020]]])
        z = dict(goal=np.array([0.,.025]),state=positions)
        np.testing.assert_allclose(components(z,1),[-5.,-3.])

    def test_prefer_lateral_correction_on_third_push(self):
        z = dict(ticks=np.array([0,160,320,480]),phase=np.full(480,2),
                 actions=np.array([[0.,0.,.09,0.,.4]]*3),
                 studio_ticks=np.arange(0,481,16),servo_ticks=np.array([256,336,432]),
                 servo_delta=np.array([[0.,.008],[0.,.001],[0.,.003]]))
        self.assertEqual(z['studio_ticks'][poster(z)],432)

    def test_count_offers_and_identify_selected_action(self):
        move = [0.,0.,.09,.004,.4]
        f = dict(body=0,commands=[move],feasible=True)
        h = dict(actor134=dict(commands=[move],left_mm=[4.]),finalists=[f,f])
        self.assertEqual(proposed(dict(horizon=h),0),(1,1,1,4.))
        self.assertEqual(proposed(dict(horizon=h),None),(1,1,1,None))
        # An unrelated rescue cannot take credit for a rejected contact.
        rescue = dict(primary=dict(h,finalists=[dict(f,feasible=False)]))
        self.assertEqual(proposed(dict(horizon=dict(h,rescue=rescue)),0),(1,1,0,None))
        self.assertEqual(proposed({},None),(0,0,0,None))
