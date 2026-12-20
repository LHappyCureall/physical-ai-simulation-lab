"""The V60 audit roster is independent of the simulator's manifest."""
FAMILIES = ('low', 'high', 'west', 'east')
TEST = ('paired', 'ablate')
BASELINE = ('v46', 'full')
CONTROLS = ('nobudget', 'nopolicy', 'noadapt', 'nospeed', 'full')
DESIGN = {'qualify': (FAMILIES[:2], 4, BASELINE),
          'paired': (FAMILIES, 27, BASELINE),
          'ablate': (FAMILIES, 2, CONTROLS)}


def roster(block):
    families, count, _ = DESIGN[block]
    return [(name, i) for name in families for i in range(count)]


def verify_schedule(bench, block):
    families, count, modes = DESIGN[block]
    actual, splits, source = bench.protocol(block)
    if (tuple(bench.FAMILIES) != FAMILIES or tuple(actual) != modes
            or any(name not in splits or splits[name][1] != count for name in families)):
        raise ValueError(f'Unexpected scene families, counts or controller order in {block}')
    return families, modes, source


def verify_cases(study, block):
    expected = roster(block)
    observed = [(r['split'], r['case']) for r in study['cases']]
    if (study['layouts'] != len(expected) or observed != expected
            or any(c['block'] != block for c in study['cases'])):
        raise ValueError(f'Incomplete or shuffled {block} study')
