"""Independent V68 test roster and definitions shared by the standard-library review."""

from clearance_lab.score_protocol import finish

FAMILIES = ('low', 'high', 'west', 'east')
TEST = ('paired', 'ablate')
BASELINE = ('v46', 'full')
CONTROLS = ('nofork', 'norotation', 'nolearn', 'noadapt', 'full')
DESIGN = {'qualify': (FAMILIES[:2], 6, BASELINE),
          'paired': (FAMILIES, 27, BASELINE),
          'ablate': (FAMILIES, 3, CONTROLS)}


def roster(block):
    families, count, _ = DESIGN[block]
    return [(s, i) for s in families for i in range(count)]


def verify_schedule(bench, block):
    families, n, order = DESIGN[block]
    modes, splits, source = bench.protocol(block)
    if (tuple(bench.FAMILIES) != FAMILIES or tuple(modes) != order or tuple(splits) != families
            or any(splits[s][1] != n or len(source(s)) != n for s in families)):
        raise ValueError(f'Unexpected {block} roster or order')
    return families, order, source


def verify_cases(study, block):
    pairs = roster(block)
    if (study['layouts'] != len(pairs)
            or [(r['block'], r['split'], r['case']) for r in study['cases']] !=
               [(block, s, i) for s, i in pairs]):
        raise ValueError(f'Missing, duplicated or shuffled records in {block}')


def targets(full):
    """The fifth-push deadline requires data. An empty set cannot meet it."""
    fifth = full['work']['by_push']['5']['search']
    passed, trials = full['successes'], full['trials']
    return dict(success_rate=passed/trials,
                at_least_65_percent=passed*100 >= 65*trials,
                at_least_70_percent=passed*100 >= 70*trials,
                search_p95_under_100_ms=full['search']['p95_under_100_ms'],
                fifth_searches=fifth['decisions'], fifth_p95_ms=fifth['p95_ms'],
                fifth_p95_under_100_ms=fifth['p95_under_100_ms'])


def fifth(row):
    """Return the last search even when the planner rejected every candidate."""
    searches = [s for s in row['searches'] if s['stroke'] == 4]
    if len(searches) > 1 or bool(searches) != row['after']['4']['searched']:
        raise ValueError('Missing or duplicated fifth search')
    if bool(searches and searches[0]['queue_length']) != (len(row['strokes']) == 5):
        raise ValueError('Fifth execution differs from search log')
    return searches[0] if searches else None
