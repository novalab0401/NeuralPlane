"""Audit two eval_team runs on the same requested cohort, allowing device differences."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path


LABELS = ('blue_win', 'red_win', 'both_lost', 'draw')


def read_run(folder):
    meta = json.loads((folder / 'summary.json').read_text())
    n = meta['fights']
    rows = {}
    with (folder / 'fights.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            i, label = int(row['fight']), row['outcome']
            steps, seconds = int(row['decisions']), float(row['seconds'])
            if i in rows or label not in LABELS or steps <= 0 or not (0 < seconds < math.inf):
                raise ValueError(f'{folder}: invalid or duplicate row {i}')
            rows[i] = (label, steps, seconds)
    if n <= 0 or set(rows) != set(range(n)):
        raise ValueError(f'{folder}: incomplete cohort')
    counts = Counter(row[0] for row in rows.values())
    counts['draw_including_both_lost'] = counts['draw'] + counts['both_lost']
    for label in (*LABELS, 'draw_including_both_lost'):
        reported = meta['outcomes'][label]
        p = counts[label] / n
        lo, hi = reported['ci95']
        if (counts[label] != reported['count'] or not math.isclose(p, reported['rate'])
                or not 0 <= lo <= p <= hi <= 1):
            raise ValueError(f'{folder}: inconsistent summary for {label}')
    if not math.isclose(sum(row[2] for row in rows.values()) / n, meta['mean_seconds']):
        raise ValueError(f'{folder}: inconsistent mean duration')
    return meta, rows


def compare(left, right):
    a, x = read_run(left)
    b, y = read_run(right)
    keys = ['fights', 'seed', 'exp', 'evaluation', 'overrides', 'blue', 'config_sha256', 'torch']
    if a['blue'] == 'actor':
        keys.extend(['actor_sha256', 'training'])
    elif a['blue'] != 'rule':
        keys.append('blue_seed')
    for key in keys:
        if a[key] != b[key]:
            raise ValueError(f'Different run conditions: {key}')
    transitions = Counter(f'{x[i][0]} -> {y[i][0]}' for i in x)
    return dict(devices=[a['device'], b['device']], fights=len(x), seed=a['seed'],
                same_outcome=sum(x[i][0] == y[i][0] for i in x),
                same_duration=sum(x[i][1:] == y[i][1:] for i in x),
                identical_rows=sum(x[i] == y[i] for i in x),
                mean_absolute_seconds=sum(abs(x[i][2] - y[i][2]) for i in x) / len(x),
                transitions=dict(sorted(transitions.items())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.left, args.right), indent=2))
