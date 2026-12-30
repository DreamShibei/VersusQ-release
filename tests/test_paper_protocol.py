"""CPU checks for the adaptive comparison stream described in Section 4.1."""

import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eval import pairwise_eval as pairwise
from eval.paper_protocol import PAPER_COUNTS, batch_sizes, discrete_outcome, sample_pairs


class SchedulingTests(unittest.TestCase):
    def test_budget_handles_fractional_batch_sizes(self):
        for n in [2, 9, 10, *PAPER_COUNTS.values()]:
            sizes = batch_sizes(n)
            self.assertEqual(len(sizes), 50)
            self.assertEqual(sum(sizes), 5 * n)
            self.assertLessEqual(max(sizes) - min(sizes), 1)
            for k in range(1, 51):
                self.assertLess(abs(sum(sizes[:k]) - k * n / 10), 1)
        self.assertEqual(batch_sizes(585).count(59), 25)

    def test_first_batch_balanced_without_mos_or_path_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.json'
            names = [f'anchor_5/{i}/clip.mp4' if i % 2 else f'folder/{i}/clip.mp4' for i in range(100)]
            with patch.object(pairwise, 'TARGET_JSON_FILE', path):
                for sign in (1, -1):
                    data = [{'image_id': name, 'score': sign * i} for i, name in enumerate(names)]
                    path.write_text(json.dumps({'annotations': data}))
                    self.assertEqual(pairwise.load_video_pool(), [{'id': k, 'path': k} for k in names])
        pairs = sample_pairs(names, {}, [], 10, random.Random(42))
        self.assertEqual(len({v for pair in pairs for v in pair}), 20)
        self.assertTrue(any(a.split('/')[0] != b.split('/')[0] for a, b in pairs))

    def test_low_degree_then_nearest_eligible_score(self):
        # d is the only degree-one video. Its existing partner a is ineligible.
        edges = [('a', 'b', 1.), ('a', 'c', 1.), ('b', 'c', 1.), ('d', 'a', 1.)]
        for nearest, far in [('b', 'c'), ('c', 'b')]:
            scores = {'a': 0., 'd': 0., nearest: .01, far: 2.}
            ratings = {name: {'rating': value} for name, value in scores.items()}
            pair, = sample_pairs('abcd', ratings, edges, 1, random.Random(12))
            self.assertEqual(set(pair), {'d', nearest})

    def test_frame_counts_checked_per_video(self):
        row = {'video_grid_thw': [[8, 12, 12], [8, 12, 12]], 'motion_actual_counts': [64, 64]}
        pairwise.check_paper_inputs(row)
        for bad in (dict(row, motion_actual_counts=[60, 68]),
                    dict(row, video_grid_thw=[[7, 12, 12], [9, 12, 12]])):
            with self.assertRaisesRegex(ValueError, '16 visual frames'):
                pairwise.check_paper_inputs(bad)

    @unittest.skipUnless(importlib.util.find_spec('scipy'), 'SciPy required')
    def test_complete_stream_matches_final_score_recovery(self):
        from eval import calc_correlation as metrics
        self.addCleanup(random.setstate, random.getstate())
        random.seed(42)
        names = [f'folder{i % 3}/{i}.mp4' for i in range(35)]
        values = {name: i / 10 for i, name in enumerate(names)}
        videos = [{'id': name} for name in names]
        db = {}
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'batch_log.jsonl'
            for i, size in enumerate(batch_sizes(len(names)), 1):
                results = []
                tasks = pairwise.sample_new_tasks(db, videos, size, i)
                for task in tasks:
                    margin = values[task['video_a']['id']] - values[task['video_b']['id']]
                    results.append(dict(task=task, pred_value=margin, score_a=discrete_outcome(margin)))
                db, entries = pairwise.update_db_with_results(db, results)
                pairwise.append_log(log, entries)
                if i == 10:
                    # Already connected, but only one fifth of the benchmark budget.
                    audit = metrics.comparison_coverage(log, values, 5 * len(names))
                    self.assertEqual(audit['connected_components'], 1)
                    self.assertEqual(audit['status'], 'incomplete')
            audit = metrics.comparison_coverage(log, values, 5 * len(names))
            self.assertEqual(audit['status'], 'success')
            self.assertEqual(len({frozenset((a, b)) for a, b, _ in db['comparisons']}), 5 * len(names))
            final, count, _ = metrics.calculate_global_scores(log, gt_scores=values)
            self.assertEqual(count, 5 * len(names))
            for key, score in final['lsqr'].items():
                self.assertAlmostEqual(score, values[key] - 1.7)
                self.assertAlmostEqual(score, db['ratings']['quality'][key]['rating'])


if __name__ == '__main__':
    unittest.main()
