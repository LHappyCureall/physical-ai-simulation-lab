"""Exercise the offline community checks without simulator data or network access."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

from tools import community_check as check


class CommunityCheck(unittest.TestCase):
    def test_local_targets(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root/'web').mkdir()
            (root/'web/index.html').write_text('<a href="#start">Go</a><div id="start"></div>')
            (root/'notes 1.md').write_text('## Sample result')
            (root/'README.md').write_text(
                '[One](notes%201.md#sample-result) [External](https://example.org/skip)\n'
                f'[Two](https://github.com/{check.REPO}/blob/main/notes%201.md)\n'
                '```md\n[Ignored](missing.md)\n```\n')
            self.assertIn('3 local links', check.check_links(root))
            url = f'https://github.com/{check.REPO}/issues/new?template=bug.md'
            self.assertEqual(check.destination(root, root/'README.md', url),
                             root/'.github/ISSUE_TEMPLATE/bug.md')
            (root/'web/index.html').write_text('<video poster="missing.png"></video>')
            with self.assertRaisesRegex(ValueError, 'missing.png'):
                check.check_links(root)
            (root/'notes 1.md').write_text('## Renamed')
            with self.assertRaisesRegex(ValueError, 'sample-result'):
                check.check_links(root)

    def test_index_ranges(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'docs').mkdir()
            page = root/'docs/EXPERIMENTS.md'
            page.write_text('| [V1-24](a) |\n| [V26–48](b) |', encoding='utf8')
            with self.assertRaisesRegex(ValueError, '25'):
                check.check_index(root)

    def test_peak_drift_and_pairing(self):
        # A neighbor leaves the permitted disk for just one tick, then returns.
        p = check.TICK.pack
        still = p(0., 0., 0., 0., 0., 0.)
        moved = p(0., 0., 0., 0., 0., .021)
        raw = still+moved+still*(2*104*3-2)
        rows = [dict(id=f'{s}-{i:03d}', ticks=3, goal=[0., 0.], search_ms=[87.])
                for s in ('low', 'high') for i in range(52)]
        data = dict(motion_sha256=sha256(raw).hexdigest(), trials={'V46': rows, 'V48': rows.copy()},
                    check={'V46': [103, 104, 1, 87.], 'V48': [104, 104, 0, 87.]})
        results = dict(trials=104, within_10_mm=104, search=dict(decisions=104, p95_ms=87.))
        summary = dict(v46=dict(**results, successes=103, breaches=1),
                       full=dict(**results, successes=104, breaches=0),
                       paired=dict(v46_vs_full=dict(both=103, gained=1, lost=0)))
        self.assertIn('103/104', check.check_trials(BytesIO(raw), data, summary))
        site = {r['id']: [0.]*4 for r in rows}
        with self.assertRaisesRegex(ValueError, 'Web explorer mismatch'):
            check.check_trials(BytesIO(raw), data, summary, site)
        with self.assertRaisesRegex(ValueError, 'Truncated'):
            check.check_trials(BytesIO(raw[:-1]), data, summary)
        data['trials']['V48'].reverse()
        with self.assertRaisesRegex(ValueError, 'layouts'):
            check.check_trials(BytesIO(raw), data, summary)


if __name__ == '__main__':
    unittest.main()
