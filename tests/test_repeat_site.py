import unittest
from html.parser import HTMLParser
from pathlib import Path
import re
from tools.repeat_site import contact_tapes,robot


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.films = []

    def handle_starttag(self,tag,attrs):
        d = dict(attrs)
        if 'id' in d:
            self.ids.append(d['id'])
        if 'data-film' in d:
            self.films.append(d['data-film'])


class SiteTests(unittest.TestCase):
    def test_mounts(self):
        page = Page()
        page.feed(Path('web/repeat.html').read_text(encoding='utf8'))
        self.assertEqual(len(set(page.ids)),len(page.ids))
        self.assertCountEqual(page.films,['early','gain','loss','lateral','studio'])
        targets = set(re.findall(r"\$\('([A-Za-z]+)'\)",Path('web/repeat.js').read_text(encoding='utf8')))
        self.assertFalse(targets-set(page.ids))

    def test_comparisons(self):
        r = contact_tapes(robot.ROOT,'low',0)['streams']
        self.assertEqual(len(set(map(len,r))),1)
        self.assertTrue(max(r[0])>0)
        self.assertEqual(max(r[2]),0)
        self.assertEqual(max(r[4]),0)
