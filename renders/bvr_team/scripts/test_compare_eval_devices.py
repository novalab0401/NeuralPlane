"""File-level checks for evaluation reproducibility reports."""
import json
from pathlib import Path
import tempfile
import unittest

from compare_eval_devices import compare


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a, self.b = Path(tmp.name) / 'a', Path(tmp.name) / 'b'
        counts = dict(blue_win=1, red_win=1, draw=0, both_lost=0, draw_including_both_lost=0)
        self.meta = dict(fights=2, seed=21, exp=2, evaluation={}, overrides={}, mean_seconds=2,
                         config_sha256='cfg', blue='actor', actor_sha256='actor', training={}, torch='test',
                         outcomes={k: dict(count=n, rate=n/2, ci95=[0, 1]) for k, n in counts.items()})
        for folder, device in [(self.a, 'cpu'), (self.b, 'cuda:0')]:
            folder.mkdir()
            self.meta['device'] = device
            (folder / 'summary.json').write_text(json.dumps(self.meta))
        self.header = 'fight,outcome,decisions,seconds\n'
        self.rows = self.header + '0,blue_win,1,1\n1,red_win,3,3\n'
        (self.a / 'fights.csv').write_text(self.rows)
        (self.b / 'fights.csv').write_text(self.rows)

    def test_paired_by_id_even_with_matching_totals(self):
        self.assertEqual(compare(self.a, self.b)['identical_rows'], 2)
        (self.b / 'fights.csv').write_text(self.header + '1,blue_win,3,3\n0,red_win,1,1\n')
        result = compare(self.a, self.b)
        self.assertEqual(result['same_outcome'], 0)
        self.assertEqual(result['same_duration'], 2)

    def test_mismatched_source(self):
        for field in ('seed', 'actor_sha256', 'config_sha256'):
            (self.b / 'summary.json').write_text(json.dumps({**self.meta, field: 'changed'}))
            with self.assertRaisesRegex(ValueError, field):
                compare(self.a, self.b)

    def test_duplicate_incomplete_and_inconsistent(self):
        for bad in [self.rows.replace('1,red', '0,red'), self.header, self.rows.replace('red_win', 'draw')]:
            (self.b / 'fights.csv').write_text(bad)
            with self.assertRaises(ValueError):
                compare(self.a, self.b)


if __name__ == '__main__':
    unittest.main()
