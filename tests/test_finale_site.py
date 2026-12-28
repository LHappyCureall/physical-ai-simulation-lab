"""Checks for alignment of the V120 plots with the commands and their sensor history."""
from unittest import TestCase

from tools.finale_site import check_layout


def trial(n):
    moves = [dict(push=i, start=-1, end=1, curve=[[0.,0.]]*3) for i in range(1,n+1)]
    arm = dict(moves=[{} for _ in moves],timeline=moves)
    used = [.4,.1,.45,.1] if n==5 else None
    search = {k:dict(finish={},first=used if k==5 else []) for k in range(2,n+1)}
    search[4].update(queued=[.4,.1,.48,.1],issued=used)
    def profile():
        return [[[0.,0.,0.] for _ in range(4)] for _ in range(9)]
    timing = {k:dict(angular=profile(),angular_measured=profile(),profile_valid=[True]*9)
              for k in range(2,n+1)}
    return dict(arms=[arm,arm],search=search,timing=timing,errors=[[] for _ in timing])


class TestFinaleSite(TestCase):
    def test_planned_stroke_can_change_or_be_cancelled(self):
        check_layout(trial(4))
        check_layout(trial(5))

    def test_display_cannot_substitute_original_plan_for_execution(self):
        record = trial(5)
        record['search'][4]['issued'] = record['search'][4]['queued']
        with self.assertRaisesRegex(ValueError,'Fifth command'):
            check_layout(record)

    def test_peak_and_orbital_motion_are_required(self):
        record = trial(5)
        record['timing'][2]['profile_valid'][4] = False
        with self.assertRaisesRegex(ValueError,'peak'):
            check_layout(record)
        record = trial(5)
        record['timing'][2]['angular_measured'][0].pop()
        with self.assertRaisesRegex(ValueError,'orbital'):
            check_layout(record)

    def test_cannot_silently_remove_a_tick_or_a_forecast(self):
        record = trial(4)
        record['arms'][1]['timeline'][2]['curve'].pop()
        with self.assertRaisesRegex(ValueError,'lift samples'):
            check_layout(record)
        record = trial(4)
        del record['timing'][2]
        with self.assertRaisesRegex(ValueError,'prediction'):
            check_layout(record)
