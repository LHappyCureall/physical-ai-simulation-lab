"""Independent V64 test roster and definitions shared by the standard-library review."""

FAMILIES = ('low', 'high', 'west', 'east')
TEST = ('paired', 'ablate')
BASELINE = ('v46', 'full')
CONTROLS = ('noprobe', 'noexpand', 'noreach', 'noadapt', 'full')
DESIGN = {'qualify': (FAMILIES[:2], 5, BASELINE),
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


def finish(row):
    """Account for every trajectory, including stopped, already solved or breached ones."""
    state = row['after']['4']
    if state['breach']:
        return 'breached_earlier'
    if state['passed']:
        return 'retained' if row['success'] else 'lost'
    if not state['executed']:
        return 'stopped_earlier'
    if not state['searched']:
        return 'no_search'
    if state['best_queue_mm'] is None:
        return 'none_feasible'
    if row['success']:
        return 'recovered'
    if row['peak_mm'] > 20.:
        return 'new_breach'
    if state['best_queue_mm'] > 10.:
        return 'no_forecast_hit'
    return 'forecast_miss' if state['selected_queue_mm'] <= 10. else 'missed_alternative'
