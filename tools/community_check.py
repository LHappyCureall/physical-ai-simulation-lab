"""Check local onboarding links and rescore the small Franka bundle offline."""
from hashlib import sha256
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
from statistics import quantiles
from struct import Struct
import subprocess
import sys
from urllib.parse import parse_qs, unquote, urlsplit
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
REPO = 'LHappyCureall/physical-ai-simulation-lab'
TICK = Struct('<6f')


def destination(root, page, href):
    """Map relative links and this repository's GitHub main links to local paths."""
    url = urlsplit(href)
    path = unquote(url.path)
    if not path:
        return None
    if url.scheme or url.netloc:
        if url.netloc == 'github.com' and path == f'/{REPO}/issues/new':
            template = parse_qs(url.query).get('template')
            if template:
                return root/'.github/ISSUE_TEMPLATE'/template[0]
        prefixes = {'github.com': ('blob/main', 'tree/main', 'raw/main'),
                    'raw.githubusercontent.com': ('main',)}
        for route in prefixes.get(url.netloc, ()):
            prefix = f'/{REPO}/{route}/'
            if path.startswith(prefix):
                return root / path[len(prefix):]
        return None
    if path.startswith('/'):
        return root/'web'/path.lstrip('/')
    return page.parent / path


class Site(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in ('src', 'href', 'poster') and value:
                self.links.append((self.getpos()[0], value))
            if name == 'data-clip' and value:
                self.links.extend((self.getpos()[0], value+ext) for ext in ('.mp4', '.jpg'))
            if name == 'id':
                self.ids.add(value)


def markdown_links(text):
    """Inline links and images, including images nested in a link."""
    fence = None
    for i, line in enumerate(text.splitlines(), 1):
        marker = line.strip()[:3]
        if marker in ('```', '~~~'):
            fence = None if marker == fence else marker
        elif not fence:
            for href in re.findall(r'\]\(<?([^)>\s]+)', line):
                yield i, href


def has_section(page, fragment):
    """Follow the plain Markdown headings used by this project's section links."""
    for line in page.read_text(encoding='utf8').splitlines():
        heading = re.match(r'^#{1,6}\s+(.+)', line)
        if heading:
            title = re.sub(r'[^\w -]', '', heading[1].strip().lower())
            if fragment == title.replace(' ', '-'):
                return True
    return False


def check_links(root):
    pages = list(root.glob('*.md'))
    for folder in ('docs', 'examples', 'tutorials', '.github'):
        pages.extend((root/folder).rglob('*.md'))
    pages.append(root/'web/index.html')
    for page in ('bound.html','recovery.html','relay.html','lateral.html','tandem.html','vector.html','anchor.html','rescue.html','reserve.html','finale.html','guard.html','descent.html','focus.html','pivot.html','phase.html','brake.html','repeat.html','belief.html','steady.html','choice.html','evidence.html','carry.html','pulse.html','regain.html'):
        if (root/'web'/page).is_file():
            pages.append(root/'web'/page)
    errors = []
    checked = 0
    for page in sorted(pages):
        if not page.is_file():
            errors.append(str(page.relative_to(root)))
            continue
        text = page.read_text(encoding='utf8')
        if page.suffix == '.html':
            site = Site()
            site.feed(text)
            links = site.links
        else:
            links = markdown_links(text)
        for line, href in links:
            target = destination(root, page, href)
            fragment = unquote(urlsplit(href).fragment)
            if page.suffix == '.md' and href.startswith('#') and fragment:
                target = page
            if target is not None:
                checked += 1
                if target.resolve().is_relative_to(root) and target.exists():
                    if not fragment or target.suffix != '.md' or has_section(target, fragment):
                        continue
            elif page.suffix == '.html' and href.startswith('#') and len(href) > 1:
                checked += 1
                if unquote(href[1:]) in site.ids:
                    continue
            else:
                continue
            errors.append(f'{page.relative_to(root)}:{line}  {href}')
    if errors:
        raise ValueError('Broken local links\n'+'\n'.join(errors))
    return f'{checked} local links in {len(pages)} documents'


def check_index(root):
    text = (root/'docs/EXPERIMENTS.md').read_text(encoding='utf8')
    found = set()
    for first, last in re.findall(r'^\|\s*\[V(\d+)(?:[–-]V?(\d+))?\]', text, re.M):
        found.update(range(int(first), int(last or first)+1))
    missing = set(range(1, max(found | {48})+1))-found
    if missing:
        raise ValueError(f'Experiment index missing versions {sorted(missing)}')
    return f'{len(found)} versions in the experiment index'


def check_starter(root):
    """Compute each result independently of the starter's executable and check table."""
    reference = root/'reference/return'
    summary = json.loads((reference/'scores/summary.json').read_bytes())
    javascript = (root/'web/trials.js').read_text(encoding='utf8')
    rows = json.loads(javascript.partition('const trials = ')[2].strip().rstrip(';'))
    site = {key: values for key, *values in rows}
    if len(site) != len(rows):
        raise ValueError('Duplicate layout in the web explorer')
    with ZipFile(root/'examples/franka-starter.zip') as archive:
        for name, src in [('__main__.py', root/'examples/franka/score.py'),
                          ('README.md', root/'examples/franka/README.md'),
                          ('LICENSE', root/'LICENSE'), ('REUSE.md', root/'docs/REUSE.md'),
                          ('inspect.html', reference/'inspect.html')]:
            if archive.read(name).replace(b'\r\n', b'\n') != src.read_bytes().replace(b'\r\n', b'\n'):
                raise ValueError(f'Stale starter file {name}')
        data = json.loads(archive.read('trials.json'))
        if data['paired_sha256'] != sha256((reference/'scores/paired.json').read_bytes()).hexdigest():
            raise ValueError('Starter and published paired scores come from different runs')
        with archive.open('xy.bin') as motion:
            return check_trials(motion, data, summary, site)


def check_lessons(root):
    """Use the tutorial builder's own read-only check of all sources and examples."""
    result = subprocess.run([sys.executable, '-S', '-B', 'tutorials/build.py', '--check'],
                            cwd=root, capture_output=True, text=True)
    if result.returncode:
        raise ValueError(result.stderr.strip().splitlines()[-1] if result.stderr.strip() else 'Archive check failed')
    return 'Tutorials, '+result.stdout.removeprefix('PASS').strip()


def check_trials(motion, data, summary, site=None):
    ids = [f'{split}-{i:03d}' for split in ('low', 'high') for i in range(52)]
    if site is not None and (set(site) != set(ids) or any(len(v) != 4 for v in site.values())):
        raise ValueError('Wrong layout set or columns in web/trials.js')
    goals = [t['goal'] for t in data['trials']['V46']]
    digest = sha256()
    outcomes = []
    for name, key in [('V46', 'v46'), ('V48', 'full')]:
        trials = data['trials'][name]
        if [t['id'] for t in trials] != ids or [t['goal'] for t in trials] != goals:
            raise ValueError(f'{name} layouts or goals do not match')
        passed, hits, breaches, times = set(), 0, 0, []
        for trial in trials:
            size = trial['ticks']*TICK.size
            if size <= 0:
                raise ValueError('Empty motion record')
            block = motion.read(size)
            if len(block) != size:
                raise ValueError('Truncated motion record')
            digest.update(block)
            start = TICK.unpack_from(block)
            peak = 0.
            for sample in TICK.iter_unpack(block):
                if not all(map(math.isfinite, sample)):
                    raise ValueError(f'Invalid coordinates in {name} {trial["id"]}')
                peak = max(peak, math.dist(sample[2:4], start[2:4]), math.dist(sample[4:], start[4:]))
            miss, drift = math.dist(sample[:2], trial['goal'])*1000, peak*1000
            if site is not None:
                offset = 2*len(outcomes)
                published = site[trial['id']][offset:offset+2]
                if not all(math.isclose(x, y, abs_tol=1.e-8) for x, y in zip(published, (miss, drift))):
                    raise ValueError(f'Web explorer mismatch for {name} {trial["id"]}')
            hit, breach = miss <= 10, drift > 20
            hits += hit
            breaches += breach
            if hit and not breach:
                passed.add(trial['id'])
            times.extend(trial['search_ms'])
        report = summary[key]
        if (len(times) != report['search']['decisions'] or
                any(t <= 0. or not math.isfinite(t) for t in times)):
            raise ValueError(f'Invalid planning time samples for {name}')
        expected = [report['successes'], report['within_10_mm'], report['breaches'],
                    round(report['search']['p95_ms'], 2)]
        actual = [len(passed), hits, breaches, round(quantiles(times, n=100, method='inclusive')[94], 2)]
        if actual != expected or actual != data['check'][name]:
            raise ValueError(f'{name} starter result {actual} differs from published values {expected}')
        outcomes.append(passed)
    if motion.read(1) or digest.hexdigest() != data['motion_sha256']:
        raise ValueError('Motion checksum or length mismatch')
    before, after = outcomes
    pair = summary['paired']['v46_vs_full']
    if (len(before & after), len(before-after), len(after-before)) != (pair['both'], pair['lost'], pair['gained']):
        raise ValueError('Matched outcomes disagree with the paired summary')
    return f'Franka starter, V46 {len(before)}/104 and V48 {len(after)}/104'


def main():
    failed = False
    for check in (check_links, check_index, check_starter, check_lessons):
        try:
            print('PASS', check(ROOT))
        except (OSError, BadZipFile, ValueError, KeyError, TypeError) as exc:
            print('FAIL', check.__name__, exc, file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
