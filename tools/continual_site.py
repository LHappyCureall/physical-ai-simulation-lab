"""Pack a standalone V52 review and export the audited layout comparison for GitHub Pages."""
import json
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

from continual_lab.score_report import report

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO/'reference/continual'
WEB = REPO/'web'
START = '''from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile, Path as ArchivePath
import sys
from score_report import report

parser = ArgumentParser(description="Check archived V52 scores without a simulator")
parser.add_argument("--csv",type=Path,help="Write an additional CSV to a new path")
args = parser.parse_args()
app = Path(sys.argv[0])
if app.is_dir() or app.suffix == ".py":
    report(Path(__file__).resolve().parent,args.csv)
else:
    with ZipFile(app) as bundle:
        report(ArchivePath(bundle),args.csv)
'''
README = """# V52 results review

Run `python v52-review.zip` with Python 3.10+ to recount all 108 primary
pairs and the separate component study. Add `--csv results.csv` to create
a table. To explore the recorded trials, extract the archive and open
`inspect.html` in a browser.

This program checks archived score tables and recorded planning times. It
does not run the simulator, retrain a model or measure local latency. The
original code and text are MIT licensed. Research data, media and model
files have separate terms. See the [reuse guide](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/REUSE.md)
and [full methods](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/CONTINUAL_RESULTS.md).
"""


def export(study):
    """One row per primary reset in surface and index order."""
    result = {}
    for mode in ('v46','full'):
        s = study[mode]
        result[mode] = dict(passed=s['successes'],p95=s['search']['p95_ms'])
    result['cases'] = []
    for pair in study['cases']:
        def trial(m):
            r = pair[m]
            return [r['final_mm'],r['peak_mm'],r['success'],len(r['strokes'])]
        changes = [s['stroke']+1 for s in pair['full']['searches'] if s['changed']]
        result['cases'].append([pair['split'],pair['case'],trial('v46'),trial('full'),changes])
    return 'const paired52 = '+json.dumps(result,allow_nan=False,separators=(',',':'))+'\n'


def bundle():
    report(STUDY)
    study = json.loads((STUDY/'scores/paired.json').read_bytes())
    (WEB/'paired.js').write_text(export(study),encoding='utf8',newline='\n')
    dst = REPO/'examples/v52-review.zip'
    members = {'__main__.py':START.encode(),'README.md':README.encode(),
               'score_report.py':(REPO/'continual_lab/score_report.py').read_bytes(),
               'LICENSE':(REPO/'LICENSE').read_bytes(),
               'inspect.html':(STUDY/'inspect.html').read_bytes()}
    for f in ('paired','ablate','replay','summary'):
        name = f'scores/{f}.json'
        members[name] = (STUDY/name).read_bytes()
    with ZipFile(dst,'w') as z:
        for name,content in members.items():
            z.writestr(ZipInfo(name),content,compress_type=ZIP_DEFLATED,compresslevel=6)
    print(dst,dst.stat().st_size)


if __name__ == '__main__':
    bundle()
