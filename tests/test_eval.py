"""CPU tests for pair scheduling, failure handling and complete-graph scoring."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import pairwise_eval as pairwise

if importlib.util.find_spec('scipy'):
    from eval import calc_correlation as metrics
else:
    metrics = None
requires_metrics = unittest.skipUnless(metrics, 'NumPy and SciPy are required for metric tests')


def comparison(a, b, prediction):
    return {'path_a': str(a), 'path_b': str(b), 'pred_value': prediction}


class RationaleTests(unittest.TestCase):
    def test_untagged_rationale_needs_explicit_normalization(self):
        plain = 'Video 1 is sharper.<|im_end|>'
        self.assertEqual(pairwise.apply_cot_intervention(plain, 'replay', 'a', {}), plain)
        with self.assertRaisesRegex(ValueError, 'canonicalize_cot'):
            pairwise.apply_cot_intervention(plain, 'empty', 'a', {})
        tagged = pairwise.canonicalize_cot_completion(plain)
        empty = pairwise.apply_cot_intervention(tagged, 'empty', 'a', {})
        self.assertEqual(pairwise.extract_think_body(empty).strip(), '')

    def test_shuffled_rationales_require_distinct_sources(self):
        raw = {'a': 'Sharper.', 'b': 'Blurrier.'}
        with self.assertRaisesRegex(ValueError, 'two distinct'):
            pairwise.build_donor_map({'a': raw['a']}, 0)
        with self.assertRaisesRegex(ValueError, 'canonicalize_cot'):
            pairwise.build_donor_map(raw, 0)
        tagged = {key: pairwise.canonicalize_cot_completion(text) for key, text in raw.items()}
        cfg = {'donor_map': pairwise.build_donor_map(tagged, 0)}
        result = pairwise.apply_cot_intervention(tagged['a'], 'shuffled', 'a', cfg)
        self.assertEqual(result, tagged['b'])


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.log = self.root / 'batch_log.jsonl'
        self.gt = {f'{i}.mp4': float(i) for i in range(6)}
        annotations = [{'image_id': key, 'score': value} for key, value in self.gt.items()]
        (self.root / 'bench_resolved.json').write_text(json.dumps({'annotations': annotations}))

    @requires_metrics
    def test_failures_never_update_lsq(self):
        def video(name):
            return {'id': name, 'path': name, 'default_rating': 1200}

        task = {'dim_key': 'quality', 'video_a': video('a'), 'video_b': video('b'), 'task_id': '1'}
        valid = {'task': task, 'score_a': 1, 'pred_value': 0.8}
        invalid = [dict(valid, score_a=0, pred_value=value) for value in (None, float('nan'), float('inf'))]
        db, logs = pairwise.update_db_with_results({}, [valid, *invalid])
        self.assertEqual(db['comparisons'], [('a', 'b', 0.8)])
        for name, expected in [('a', 0.4), ('b', -0.4)]:
            self.assertEqual(db['ratings']['quality'][name]['match_count'], 1)
            self.assertAlmostEqual(db['ratings']['quality'][name]['rating'], expected)
        for row in logs[1:]:
            self.assertIsNone(row['pred_value'])
            self.assertIsNone(row['user_score_a'])
        json.dumps(logs, allow_nan=False)

    @requires_metrics
    def test_repeated_task_ids_cannot_fill_the_comparison_budget(self):
        # One spanning tree copied six times has 5N rows but only N-1 tasks.
        videos = list(self.gt)
        tasks = []
        for i, (a, b) in enumerate(zip(videos, videos[1:])):
            task = dict(task_id=f'task_1_{i}', dim_key='quality',
                        video_a=dict(id=a, path=a), video_b=dict(id=b, path=b))
            tasks.append(dict(task=task, pred_value=-1., score_a=-1))
        _, logs = pairwise.update_db_with_results({}, tasks)
        self.assertEqual([row['task_id'] for row in logs], [r['task']['task_id'] for r in tasks])
        pairwise.append_log(self.log, logs * 6)
        audit = metrics.comparison_coverage(self.log, self.gt, 30)
        self.assertEqual(audit['status'], 'incomplete')
        self.assertEqual(audit['total_matches'], 5)
        self.assertEqual(audit['failed_matches'], 25)
        self.assertIsNone(metrics.process_single_bench(self.root, expected_matches=30)[1])
        _, count, _ = metrics.calculate_global_scores(self.log, gt_scores=self.gt)
        self.assertEqual(count, 5)

    @requires_metrics
    def test_repeated_pairs_with_distinct_or_missing_task_ids(self):
        rows = [comparison(i, i + 1, -1.) for i in range(5)]
        for group in range(2):
            pairwise.append_log(self.log, [dict(row, task_id=f'task_{group}_{i}') for i, row in enumerate(rows)])
        pairwise.append_log(self.log, rows)  # Legacy rows have no task ID.
        self.assertEqual(metrics.comparison_coverage(self.log, self.gt, 15)['status'], 'success')

    @requires_metrics
    def test_only_one_valid_comparison_does_not_get_perfect_scores(self):
        pairwise.append_log(self.log, [comparison(0, 1, None), comparison(2, 3, None), comparison(4, 5, -0.5)])
        audit = metrics.comparison_coverage(self.log, self.gt)
        self.assertEqual(audit['failed_matches'], 2)
        self.assertEqual(audit['total_matches'], 1)
        self.assertEqual(audit['num_videos'], 2)
        self.assertEqual(audit['connected_components'], 5)
        self.assertIsNone(metrics.process_single_bench(self.root)[1])
        diagnostic = metrics.process_single_bench(self.root, allow_incomplete=True)[1]
        self.assertEqual(diagnostic["status"], "incomplete")
        self.assertEqual(diagnostic["count"], 2)

    @requires_metrics
    def test_legacy_logs_restore_only_the_missing_suffix(self):
        gt = {"a.mov.mp4": 1, "b.mp4.mp4": 2, "c.mov": 3}
        pairwise.append_log(self.log, [comparison("a.mov", "b.mp4", -0.5),
                                       comparison("b.mp4", "c.mov", -0.5)])
        self.assertEqual(metrics.comparison_coverage(self.log, gt)["status"], "success")
        ratings, count, _ = metrics.calculate_global_scores(self.log, gt_scores=gt, incremental_step=0)
        self.assertEqual(count, 2)
        self.assertEqual(set(ratings["lsqr"]), set(gt))

    @requires_metrics
    def test_disconnected_graph_and_incomplete_budget(self):
        pairwise.append_log(self.log, [comparison(i, i + 1, -0.5) for i in (0, 2, 4)])
        audit = metrics.comparison_coverage(self.log, self.gt)
        self.assertEqual(audit['coverage'], 1)
        self.assertEqual(audit['connected_components'], 3)
        self.assertEqual(audit['status'], 'incomplete')
        pairwise.append_log(self.log, [comparison(i, i + 1, -0.4) for i in (1, 3)])
        self.assertEqual(metrics.comparison_coverage(self.log, self.gt, 6)['status'], 'incomplete')
        self.assertEqual(metrics.comparison_coverage(self.log, self.gt, 5)['status'], 'success')
        _, result, _, _ = metrics.process_single_bench(self.root, expected_matches=5)
        self.assertAlmostEqual(result['srcc'], 1.0)
        self.assertEqual(result['num_comparisons'], 5)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch is required for head tests')
    def test_head_weight_round_trip(self):
        import torch
        from torch import nn

        original = nn.Sequential(nn.Linear(5, 3), nn.GELU(), nn.Dropout(0.1), nn.Linear(3, 1)).eval()
        state = original.state_dict()
        restored = pairwise.build_regression_head(state, 5).eval()
        sample = torch.arange(10, dtype=torch.float32).reshape(2, 5)
        torch.testing.assert_close(original(sample), restored(sample))
        with self.assertRaisesRegex(ValueError, 'No margin regression head'):
            pairwise.build_regression_head({}, 5)
        with self.assertRaisesRegex(ValueError, 'Unexpected regression input'):
            pairwise.build_regression_head(state, 4)

    @requires_metrics
    def test_metric_cli_refuses_missing_benchmark(self):
        # Keep generated result files local to this temporary copy of the CLI.
        script = self.root / 'calc_correlation.py'
        shutil.copyfile(ROOT / 'eval/calc_correlation.py', script)
        shutil.copyfile(ROOT / 'eval/paper_protocol.py', self.root / 'paper_protocol.py')
        result = self.root / 'results'
        bench = result / 'sample'
        bench.mkdir(parents=True)
        (result / 'eval_config.json').write_text(json.dumps({'benches': ['sample', 'missing']}))
        shutil.copyfile(self.root / 'bench_resolved.json', bench / 'sample_resolved.json')
        pairwise.append_log(bench / 'batch_log.jsonl', [comparison(i, i + 1, -0.5) for i in range(5)])
        cli = [sys.executable, str(script), str(result)]
        proc = subprocess.run(cli, capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        output = self.root / 'correlation_results_results.json'
        report = json.loads(output.read_text())
        self.assertEqual(report['results']['missing']['status'], 'failed')
        self.assertNotIn('average', report)
        proc = subprocess.run(cli + ['--bench', 'sample'], capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(output.read_text())['average']['num_benches'], 1)

    def test_sampling_and_task_ids_are_reproducible(self):
        videos = [{'id': name, 'is_anchor': False, 'default_rating': 1200, 'category': 'default'}
                  for name in self.gt]
        random_state = pairwise.random.getstate()
        self.addCleanup(pairwise.random.setstate, random_state)

        def schedule():
            pairwise.random.seed(42)
            return [task for loop in range(3) for task in pairwise.sample_new_tasks({}, videos, 5, loop)]

        tasks = schedule()
        self.assertEqual(schedule(), tasks)
        self.assertEqual(len({task['task_id'] for task in tasks}), 15)

    def test_results_in_task_order_and_dead_workers(self):
        workers = [SimpleNamespace(exitcode=None) for _ in range(2)]
        chunks = [[{'task_id': i}] for i in range(2)]
        queue = Queue()
        for i in (1, 0):
            queue.put((i, [{'task': chunks[i][0]}]))
        results = pairwise.collect_results(workers, queue, chunks, 1)
        self.assertEqual([r['task']['task_id'] for r in results], [0, 1])
        with self.assertRaises(TimeoutError):
            pairwise.collect_results(workers, queue, chunks, 0.001)
        workers[0].exitcode = 1
        with self.assertRaisesRegex(RuntimeError, "exited early"):
            pairwise.collect_results(workers, queue, chunks, 1)

    def test_cannot_reuse_output_paths(self):
        self.log.write_text("old data")
        with self.assertRaises(FileExistsError):
            pairwise.check_output_paths(self.log)
        with self.assertRaises(FileExistsError):
            pairwise.check_output_paths(self.root / 'same', self.root / 'same')
        proc = self.run_bench(self.root, self.root, 'LIVE-VQC')
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn('RESULT_BASE must be empty', proc.stderr)
        self.assertEqual(self.log.read_text(), "old data")

    def run_bench(self, result, *args, **environ):
        env = dict(os.environ, EVAL_PY_BIN=sys.executable, VERSUSQ_ROOT=str(ROOT),
                   MAX_LOOPS_OVERRIDE='', RESULT_BASE=str(result),
                   DATA_ROOT=str(ROOT / 'data'))
        for key in ('EVAL_PROTOCOL', 'SLOWFAST_SOURCE', 'FRAMES'):
            env.pop(key, None)
        env.update(environ)
        return subprocess.run(['bash', str(ROOT / 'eval/eval_bench.sh'), *map(str, args)],
                              capture_output=True, text=True, env=env, timeout=30)

    def test_optional_automatic_frame_sampling(self):
        from eval import compare_pair
        from unittest.mock import patch
        import io
        video = self.root / 'video.mp4'
        video.touch()

        def capture(rank, jobs, output, *args):
            self.assertNotIn('FPS_MIN_FRAMES', os.environ)
            self.assertNotIn('FPS_MAX_FRAMES', os.environ)
            self.assertEqual(os.environ['MOTION_FEATURE_STRICT'], '1')
            tasks = jobs.get_nowait()
            output.put((rank, [dict(task=t, error=None, pred_value=0., score_a=0) for t in tasks]))

        argv = ['compare_pair.py', str(self.root), str(video), str(video), '--feature-dir', str(self.root)]
        with patch.dict(os.environ, FRAMES='auto', FPS_MIN_FRAMES='8', FPS_MAX_FRAMES='8'), \
                patch.object(sys, 'argv', argv), patch.object(compare_pair, 'inference_worker', capture), \
                patch.object(sys, 'stdout', io.StringIO()):
            compare_pair.main()
        self.assertNotEqual(self.run_bench(self.root, '--list', FRAMES='invalid').returncode, 0)

    def test_paper_is_the_default_with_exact_budgets(self):
        from eval.paper_protocol import PAPER_COUNTS
        proc = self.run_bench(self.root, '--list')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        records = {line.split()[0]: line for line in proc.stdout.splitlines()}
        self.assertEqual([name for name, line in records.items() if line.endswith('default=True')],
                         list(PAPER_COUNTS))
        for name, count in PAPER_COUNTS.items():
            self.assertIn(f'{count} videos, {5 * count} pairs in 50 batches', records[name])
        self.assertEqual(proc.stdout, self.run_bench(self.root, '--list', EVAL_PROTOCOL='paper').stdout)
        for overrides in [dict(EVAL_PROTOCOL='original'), dict(MAX_LOOPS_OVERRIDE='51'), dict(FRAMES='15')]:
            self.assertNotEqual(self.run_bench(self.root, '--list', **overrides).returncode, 0)

    @requires_metrics
    def test_connected_short_run_is_excluded_even_with_all_videos(self):
        scripts = self.root / 'eval'
        scripts.mkdir()
        for name in ('calc_correlation.py', 'resolve_video_paths.py', 'paper_protocol.py'):
            shutil.copyfile(ROOT / 'eval' / name, scripts / name)
        annotations = self.root / 'data/test_json_files'
        annotations.mkdir(parents=True)
        shutil.copyfile(self.root / 'bench_resolved.json', annotations / 'LIVE-VQC_total_ds_score.json')
        videos = self.root / 'datasets/LIVE-VQC'
        videos.mkdir(parents=True)
        for name in self.gt:
            (videos / name).touch()
        (scripts / 'precompute_slowfast_features.py').write_text('')
        # A 6-video cycle is connected after 10 batches (6 of 30 scheduled pairs).
        (scripts / 'pairwise_eval.py').write_text("""
import json, os, sys
from pathlib import Path
def arg(key):
    return sys.argv[sys.argv.index(key) + 1]
assert arg('--max_loops') == '10' and '--batch_size' not in sys.argv
assert os.environ['VERSUSQ_PAPER_EVAL'] == '1'
ids = [r['image_id'] for r in json.loads(Path(arg('--target_json_file')).read_text())['annotations']]
with open(arg('--log_path'), 'w') as f:
    for a, b in zip(ids, ids[1:] + ids[:1]):
        print(json.dumps(dict(path_a=a, path_b=b, pred_value=0.5)), file=f)
ratings = {name: dict(match_count=2, rating=0.0) for name in ids}
Path(arg('--db_path')).write_text(json.dumps(dict(ratings=dict(quality=ratings))))
""")
        result = self.root / 'result'
        proc = self.run_bench(result, self.root, 'LIVE-VQC', VERSUSQ_ROOT=str(self.root),
                              DATASETS_DIR=str(self.root / 'datasets'), DATA_ROOT=str(self.root / 'data'),
                              MAX_LOOPS_OVERRIDE='10')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        entry = json.loads((result / 'summary.json').read_text())['results']['LIVE-VQC']
        self.assertEqual(entry['status'], 'partial')
        self.assertEqual(entry['connected_components'], 1)
        self.assertEqual(entry['total_matches'], 6)
        self.assertEqual(entry['expected_matches'], 30)
        proc = subprocess.run([sys.executable, str(scripts / 'calc_correlation.py'), str(result)],
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn('Excluding it from scoring', proc.stdout)

    @requires_metrics
    def test_failed_worker_and_incomplete_cache(self):
        # Run real orchestration and resolution with CPU stubs for the two GPU programs.
        scripts = self.root / 'eval'
        scripts.mkdir()
        for name in ('calc_correlation.py', 'resolve_video_paths.py', 'paper_protocol.py'):
            shutil.copyfile(ROOT / 'eval' / name, scripts / name)
        json_dir = self.root / 'data/test_json_files'
        json_dir.mkdir(parents=True)
        shutil.copyfile(self.root / 'bench_resolved.json', json_dir / 'LIVE-VQC_total_ds_score.json')
        videos = self.root / 'datasets/LIVE-VQC'
        videos.mkdir(parents=True)
        for name in self.gt:
            (videos / name).touch()
        cache = self.root / 'cache/paper/LIVE-VQC_motion_features'
        cache.mkdir(parents=True)
        (cache / 'partial.pt').touch()
        (scripts / 'precompute_slowfast_features.py').write_text("""
import os
import sys
from pathlib import Path
assert sys.argv[sys.argv.index('--num_gpus') + 1] == '0'
assert '--skip_existing' in sys.argv
assert Path(sys.argv[sys.argv.index('--checkpoint') + 1]).resolve() == Path(__file__).resolve().parents[1]
assert not {'VERSUSQ_VLLM_PLUGIN', 'MOTION_MANIFEST', 'MOTION_MLP_STATE'} & os.environ.keys()
(Path(sys.argv[sys.argv.index('--output_dir') + 1]) / 'checked').touch()
""")
        (scripts / 'pairwise_eval.py').write_text("""
import json
import sys
from pathlib import Path
log = Path(sys.argv[sys.argv.index('--log_path') + 1])
log.write_text(json.dumps({'pred_value': None}))
raise SystemExit(1)
""")
        result = self.root / 'result'
        proc = self.run_bench(result, self.root, 'LIVE-VQC', VERSUSQ_ROOT=str(self.root),
                              DATASETS_DIR=str(self.root / 'datasets'), DATA_ROOT=str(self.root / 'data'),
                              MOTION_FEATURE_BASE_DIR=str(self.root / 'cache'), EVAL_SEED='71',
                              VERSUSQ_VLLM_PLUGIN='1',
                              MOTION_MANIFEST='train.json', MOTION_MLP_STATE='train.state')
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue((cache / 'checked').exists(), proc.stderr)
        entry = json.loads((result / 'summary.json').read_text())['results']['LIVE-VQC']
        self.assertEqual(entry['status'], 'failed')
        self.assertEqual(entry['total_matches'], 0)
        self.assertEqual(entry['failed_matches'], 1)
        config = json.loads((result / 'eval_config.json').read_text())
        self.assertEqual(config['seed'], 71)
        self.assertEqual(config['protocol'], 'paper')
        self.assertEqual(config['sampler'], 'adaptive_lsq')
        self.assertEqual(config['slowfast_source'], 'checkpoint')
        self.assertEqual(config['schedule']['LIVE-VQC']['comparisons'], 5 * len(self.gt))


if __name__ == '__main__':
    unittest.main()
