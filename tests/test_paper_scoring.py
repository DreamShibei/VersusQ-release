"""CPU checks for score recovery, Table 1 groups and diagnostic subsets."""

import importlib.util
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if importlib.util.find_spec('scipy'):
    from eval import calc_correlation as metrics
else:
    metrics = None


def write_log(path, comparisons):
    with path.open('w', encoding='utf-8') as f:
        for a, b, margin in comparisons:
            f.write(json.dumps({'video_a_id': str(a), 'video_b_id': str(b), 'pred_value': margin}) + '\n')


@unittest.skipUnless(metrics, 'NumPy and SciPy required')
class PaperScoringTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_signed_margins_without_scaling_offset_or_damping(self):
        log = self.root / 'pairs.jsonl'
        write_log(log, [('a', 'b', 1.5), ('c', 'b', -0.75), ('a', 'c', 2.25)])
        ratings, count, _ = metrics.calculate_global_scores(log)
        self.assertEqual(count, 3)
        self.assertAlmostEqual(sum(ratings['lsqr'].values()), 0)
        for key, score in {'a': 1.25, 'b': -0.25, 'c': -1}.items():
            self.assertAlmostEqual(ratings['lsqr'][key], score)

    def test_strict_draw_threshold_and_single_pass_elo(self):
        log = self.root / 'pairs.jsonl'
        for margin, result in [(0.2, 1), (0.1999, 0.5), (-0.1999, 0.5), (-0.2, 0)]:
            with self.subTest(margin=margin):
                write_log(log, [('a', 'b', margin)])
                ratings, _, _ = metrics.calculate_global_scores(log)
                self.assertEqual(ratings['winrate'], {'a': result, 'b': 1 - result})
                self.assertEqual(ratings['elo']['a'], 1200 + 32 * (result - 0.5))
                self.assertAlmostEqual(ratings['lsqr']['a'] - ratings['lsqr']['b'], margin)

    def test_pearson_is_computed_without_fitting_ground_truth(self):
        # Correlation of 0,1,2,3,4 with 0,0,0,0,1 is 2 / sqrt(8).
        scores = {i: float(i) for i in range(5)}
        gt = {i: float(i == 4) for i in range(5)}
        self.assertAlmostEqual(metrics.calc_srcc_plcc(scores, gt)['plcc'], 2 / 8**0.5)

    def make_run(self, benches):
        # The complete graph on 11 vertices has exactly 5N edges.
        run = self.root / 'run'
        config = {'benches': benches, 'protocol': 'paper', 'sampler': 'adaptive_lsq', 'schedule': {}}
        for name in benches:
            bench = run / name
            bench.mkdir(parents=True)
            rows = [{'image_id': str(i), 'score': i} for i in range(11)]
            (bench / 'bench_resolved.json').write_text(json.dumps({'annotations': rows}))
            sign = -1 if name in ('LSVQ', 'LIVE-VQC') else 1
            write_log(bench / 'batch_log.jsonl',
                      ((i, j, sign * (i - j)) for i, j in combinations(range(11), 2)))
            config['schedule'][name] = {'comparisons': 55}
        return config

    def score(self, config, *, diagnostic=False, **options):
        run = self.root / 'run'
        (run / 'eval_config.json').write_text(json.dumps(config))
        # The CLI saves next to its script. Redirect output to this temporary directory.
        with patch.object(metrics, '__file__', str(self.root / 'calc_correlation.py')), redirect_stdout(io.StringIO()):
            self.assertTrue(metrics.process_all_benches(run, **options))
        suffix = '_diagnostic' if diagnostic else ''
        return json.loads((self.root / f'correlation_results_run{suffix}.json').read_text())

    def test_domain_means_are_independent_and_method_specific(self):
        names = metrics.IN_DOMAIN + metrics.OUT_OF_DOMAIN
        config = self.make_run(names)
        with patch.dict(metrics.PAPER_COUNTS, dict.fromkeys(names, 11)):
            report = self.score(config)
            self.assertNotIn('average', report)
            self.assertEqual(report['plcc_definition'], 'raw_pearson')
            domains = report['domain_averages']
            for group, size, mean in [('in_domain', 2, 0.0), ('out_of_domain', 5, 0.6)]:
                self.assertEqual(set(domains[group]), {'lsqr', 'elo', 'winrate'})
                self.assertEqual(domains[group]['lsqr']['num_benches'], size)
                self.assertAlmostEqual(domains[group]['lsqr']['srcc'], mean)
                self.assertAlmostEqual(domains[group]['lsqr']['plcc'], mean)
            subset = self.score(dict(config, max_loops_override=50), bench_filter=','.join(names[:-1]))
            self.assertEqual(set(subset['domain_averages']), {'in_domain'})
            # A constant win rate leaves LSQ and Elo means unaffected.
            results = report['results']
            results['LSVQ']['methods']['winrate'] = None
            self.assertEqual(set(metrics._domain_averages(results, config)['in_domain']), {'lsqr', 'elo'})
            results['LSVQ']['status'] = 'failed'
            self.assertEqual(set(metrics._domain_averages(results, config)), {'out_of_domain'})

    def test_nonstandard_runs_do_not_receive_table_means(self):
        config = self.make_run(metrics.IN_DOMAIN)
        self.assertNotIn('domain_averages', self.score(config))  # Incorrect dataset sizes.
        with patch.dict(metrics.PAPER_COUNTS, dict.fromkeys(metrics.IN_DOMAIN, 11)):
            custom = self.score(dict(config, protocol='custom'))
            self.assertNotIn('average', custom)
            self.assertNotIn('domain_averages', custom)
            old_config = dict(config, sampler='elo')
            self.assertNotIn('domain_averages', self.score(old_config))
            # A connected but shortened historical schedule can pass its own audit.
            config['schedule']['LSVQ']['comparisons'] = 54
            path = self.root / 'run/LSVQ/batch_log.jsonl'
            path.write_text(''.join(path.read_text().splitlines(keepends=True)[:-1]))
            self.assertNotIn('domain_averages', self.score(config))

    def test_prefix_smoke_and_allow_incomplete_never_report_means(self):
        config = self.make_run(metrics.IN_DOMAIN)
        with patch.dict(metrics.PAPER_COUNTS, dict.fromkeys(metrics.IN_DOMAIN, 11)):
            prefix = self.score(config, diagnostic=True, max_comparisons=1)
            first = prefix['results']['LSVQ']
            self.assertEqual(first['full_run']['num_videos'], 11)
            self.assertEqual(first['scored_prefix']['num_videos'], 2)
            self.assertEqual(first['status'], 'diagnostic')
            smoke = self.score(dict(config, max_loops_override=10), diagnostic=True)
            permissive = self.score(config, diagnostic=True, allow_incomplete=True)
            legacy = self.score(dict(config, protocol='original'), diagnostic=True, max_comparisons=55)
            for report in (prefix, smoke, permissive, legacy):
                self.assertTrue(report['diagnostic'])
                for key in ('average', 'method_averages', 'domain_averages'):
                    self.assertNotIn(key, report)


if __name__ == '__main__':
    unittest.main()
