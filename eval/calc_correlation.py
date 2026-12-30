#!/usr/bin/env python3
"""
Compute SRCC / PLCC for every benchmark under an evaluation result directory.

Pipeline (per bench):
  1. Read batch_log.jsonl and recover global scores by least squares
  2. Read <bench>_resolved.json as ground-truth scores
  3. Normalize paths (see PATH_REPLACE_RULES, empty by default) so video IDs in batch_log match the ground truth
  4. Compute Spearman and Pearson correlations directly against the supplied scores

Usage:
  python eval/calc_correlation.py [all_bench_dir]

  all_bench_dir is RESULT_BASE of eval_bench.sh (one sub-directory per benchmark).
"""

import glob
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr, pearsonr

if __package__:
    from .paper_protocol import BATCHES, IN_DOMAIN, OUT_OF_DOMAIN, PAPER_COUNTS, discrete_outcome, solve_margins
else:
    from paper_protocol import BATCHES, IN_DOMAIN, OUT_OF_DOMAIN, PAPER_COUNTS, discrete_outcome, solve_margins


# ============================================================================
# Path normalization
# ============================================================================

# Path replacement rules: map historical path prefixes to a canonical form
# Goal: make paths in batch_log.jsonl match image_id in _resolved.json
PATH_REPLACE_RULES = []  # add (old_prefix, new_prefix) pairs here if needed


def normalize_path(path: str) -> str:
    """Normalize a video path to its canonical form for matching."""
    for old, new in PATH_REPLACE_RULES:
        if path.startswith(old):
            path = new + path[len(old):]
            break
    return path


def comparison_video_id(record, side, gt_scores):
    """Use the unmodified video ID. Legacy logs removed one trailing .mp4."""
    full_id = record.get(f"video_{side}_id")
    if full_id:
        return normalize_path(full_id)
    path = normalize_path(record[f"path_{side}"])
    if gt_scores is not None:
        # Some filenames end in .mov.mp4 or .mp4.mp4. Check the actual annotations.
        if path in gt_scores:
            return path
        if path + ".mp4" in gt_scores:
            return path + ".mp4"
    if not path.lower().endswith((".mp4", ".webm", ".mkv", ".avi", ".mov")):
        path += ".mp4"
    return path


def _comparisons(log_path, gt_scores):
    """Share log validation between the coverage audit and all three estimators."""
    seen_tasks = set()
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            pred = record.get("pred_value")
            if type(pred) not in (float, int) or not math.isfinite(pred):
                yield None
                continue
            a = comparison_video_id(record, "a", gt_scores)
            b = comparison_video_id(record, "b", gt_scores)
            if a == b or (gt_scores is not None and (a not in gt_scores or b not in gt_scores)):
                yield None
                continue
            # Repeated pairs can be independent tasks. Legacy logs may omit IDs.
            task_id = record.get("task_id")
            if task_id is not None and task_id != "":
                if type(task_id) not in (str, int) or task_id in seen_tasks:
                    yield None
                    continue
                seen_tasks.add(task_id)
            yield a, b, pred


def comparison_coverage(log_path, gt_scores, expected_matches=None, max_comparisons=None):
    """Audit a full log or its first N valid comparisons, including isolated videos."""
    ids = {name: i for i, name in enumerate(gt_scores)}
    rows, cols = [], []
    failed = 0
    if Path(log_path).is_file():
        for pair in _comparisons(log_path, ids):
            if pair is None:
                failed += 1
                continue
            a, b, _ = pair
            rows.append(ids[a])
            cols.append(ids[b])
            if max_comparisons is not None and len(rows) == max_comparisons:
                break

    n = len(ids)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    components = int(connected_components(graph, directed=False, return_labels=False))
    matched = len(set(rows) | set(cols))
    complete = (n >= 2 and matched == n and components == 1 and not failed
                and (expected_matches is None or len(rows) == expected_matches))
    return {
        "status": "success" if complete else "incomplete",
        "num_videos": matched,
        "expected_videos": n,
        "coverage": matched / n if n else 0.0,
        "connected_components": components,
        "total_matches": len(rows),
        "failed_matches": failed,
        "expected_matches": expected_matches,
    }


# ============================================================================
# Part 1: score recovery from a shared comparison stream
# ============================================================================

def _discrete_ratings(comparisons, match_counts, base_score, k_factor=32.0):
    """Appendix C. One Elo pass in log order and half a win per draw."""
    elo = dict.fromkeys(match_counts, base_score)
    wins = dict.fromkeys(match_counts, 0.0)
    for a, b, margin in comparisons:
        score = (1 + discrete_outcome(margin)) / 2
        wins[a] += score
        wins[b] += 1 - score
        expected = 1 / (1 + 10 ** ((elo[b] - elo[a]) / 400))
        change = k_factor * (score - expected)
        elo[a] += change
        elo[b] -= change
    return elo, {key: wins[key] / count for key, count in match_counts.items()}


def calculate_global_scores(jsonl_file_path, output_json_path=None,
                            base_score=1200.0, score_scale=1.0,
                            gt_scores=None, incremental_step=500,
                            max_comparisons=None):
    """Fit zero-mean scores to signed margins and compute both discrete baselines.

    base_score is the initial Elo rating only. The optional legacy score_scale
    converts the exported LSQ scores to other units without affecting outcomes.
    """
    comparisons = []
    match_counts = defaultdict(int)
    incremental_results = []
    for pair in _comparisons(jsonl_file_path, gt_scores):
        if pair is None:
            continue
        a, b, _ = pair
        comparisons.append(pair)
        match_counts[a] += 1
        match_counts[b] += 1
        if gt_scores and incremental_step > 0 and len(comparisons) % incremental_step == 0:
            snapshot = solve_margins(comparisons, match_counts.keys())
            res = calc_srcc_plcc(snapshot, gt_scores)
            if res is not None:
                incremental_results.append((len(comparisons), res))
        if max_comparisons is not None and len(comparisons) >= max_comparisons:
            break

    if not comparisons:
        print("    No valid records were read.")
        return {}, 0, incremental_results

    # Keep the historical lsqr key, including in the plotting and JSON interfaces.
    lsq = solve_margins(comparisons, match_counts.keys())
    if score_scale != 1.0:
        lsq = {key: score * score_scale for key, score in lsq.items()}
    elo, winrate = _discrete_ratings(comparisons, match_counts, base_score)
    ratings = {'lsqr': lsq, 'elo': elo, 'winrate': winrate}

    if output_json_path is not None:
        Path(output_json_path).parent.mkdir(parents=True, exist_ok=True)
        quality = {
            key: {"rating": score, "elo": elo[key], "winrate": winrate[key], "match_count": match_counts[key]}
            for key, score in lsq.items()
        }
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump({"ratings": {"quality": quality}}, f, ensure_ascii=False, indent=2, allow_nan=False)

    return ratings, len(comparisons), incremental_results


# ============================================================================
# Part 2: load ground-truth scores
# ============================================================================

def load_gt_scores(resolved_json_file):
    """
    Load ground-truth scores from <bench>_resolved.json.
    Paths are normalized first.
    """
    with open(resolved_json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    scores = {}
    for ann in data['annotations']:
        video_id = normalize_path(ann['image_id'])
        if ann.get('score') is None:
            raise ValueError(f"Missing score for video: {video_id}")
        score = float(ann['score'])
        if video_id in scores or not math.isfinite(score):
            raise ValueError(f"Duplicate video or non-finite score: {video_id}")
        scores[video_id] = score
    return scores


# ============================================================================
# Part 3: SRCC / PLCC
# ============================================================================

def calc_srcc_plcc(elo_ratings, gt_scores):
    """
    Compute SRCC and PLCC.

    :param elo_ratings: dict {video_id: predicted_rating}
    :param gt_scores:   dict {video_id: gt_score}
    :return: dict with srcc, raw plcc, count
    """
    common_ids = set(elo_ratings.keys()) & set(gt_scores.keys())

    if len(common_ids) < 2:
        return None

    video_ids = sorted(common_ids)
    pred = np.array([elo_ratings[v] for v in video_ids], dtype=np.float64)
    gt = np.array([gt_scores[v] for v in video_ids], dtype=np.float64)

    if np.ptp(pred) == 0 or np.ptp(gt) == 0:
        return None
    # Section 4.1 compares predictions directly with human judgments.
    srcc, srcc_p = spearmanr(pred, gt)
    plcc, plcc_p = pearsonr(pred, gt)
    if not np.isfinite(srcc) or not np.isfinite(plcc):
        return None

    return {
        'srcc': float(srcc),
        'srcc_p': float(srcc_p) if np.isfinite(srcc_p) else None,
        'plcc': float(plcc),
        'plcc_p': float(plcc_p) if np.isfinite(plcc_p) else None,
        'count': len(common_ids),
    }


# ============================================================================
# Part 4: process all benchmarks
# ============================================================================

def plot_scatter_all_benches(all_results, all_bench_dir, method='lsqr',
                             output_dir=None, bench_cache=None):
    """
    Draw a scatter plot per benchmark: x = predicted score (normalized to [0,1]), y = ground-truth score (normalized to [0,1]),
    with a diagonal reference line. All benchmarks are tiled 6 per row in one figure, Times New Roman font.

    :param all_results: dict {bench_name: result_dict or None} from process_all_benches
    :param all_bench_dir: result directory being processed, only used for the output file name
    :param method: 'lsqr' / 'elo' / 'winrate' / 'all'
                   'all' draws one figure per method
    :param output_dir: output directory; None uses the script directory
    :param bench_cache: dict {bench_name: (ratings_dict, gt_scores)} to avoid recomputation
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib import rcParams
    except ImportError as e:
        print(f"[plot] matplotlib is not installed, skipping plots ({e})")
        return

    # Use Times New Roman globally (falls back to serif if unavailable)
    rcParams['font.family'] = 'serif'
    rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'serif']
    rcParams['mathtext.fontset'] = 'stix'
    rcParams['axes.unicode_minus'] = False

    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(output_dir, exist_ok=True)

    methods_to_plot = ['lsqr', 'elo', 'winrate'] if method == 'all' else [method]

    # Only plot benchmarks that succeeded
    valid_benches = [(n, r) for n, r in all_results.items() if r is not None]
    if not valid_benches:
        print("[plot] No valid benchmark to plot")
        return

    bench_dir_name = os.path.basename(os.path.normpath(all_bench_dir))
    bench_cache = bench_cache or {}

    for mkey in methods_to_plot:
        # Load raw pred/gt arrays for each benchmark
        plot_items = []
        for bench_name, result in valid_benches:
            # Prefer the cache; recompute if missing
            if bench_name in bench_cache:
                ratings_dict, gt_scores = bench_cache[bench_name]
            else:
                bench_dir = os.path.join(all_bench_dir, bench_name)
                jsonl_file = os.path.join(bench_dir, "batch_log.jsonl")
                resolved_files = glob.glob(os.path.join(bench_dir, "*_resolved.json"))
                if not os.path.exists(jsonl_file) or not resolved_files:
                    continue
                gt_scores = load_gt_scores(resolved_files[0])
                ratings_dict, _, _ = calculate_global_scores(jsonl_file, gt_scores=gt_scores, incremental_step=0)

            ratings = (ratings_dict or {}).get(mkey)
            if not ratings:
                continue

            common_ids = sorted(set(ratings.keys()) & set(gt_scores.keys()))
            if len(common_ids) < 2:
                continue
            pred = np.array([ratings[v] for v in common_ids], dtype=np.float64)
            gt = np.array([gt_scores[v] for v in common_ids], dtype=np.float64)
            m_res = result.get('methods', {}).get(mkey) or {}
            plot_items.append((bench_name, pred, gt, m_res))

        if not plot_items:
            print(f"[plot][{mkey}] No benchmark to plot")
            continue

        n = len(plot_items)
        ncols = 6
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(3.2 * ncols, 3.2 * nrows),
                                 squeeze=False,
                                 facecolor='white')

        # Colors: warm orange scatter, black for everything else
        SCATTER_FACE = '#D9702E'   # warm orange (marker fill)

        for idx, (bench_name, pred, gt, m_res) in enumerate(plot_items):
            r, c = divmod(idx, ncols)
            ax = axes[r][c]
            ax.set_facecolor('white')

            # Normalize to [0,1]
            def _norm(a):
                mn, mx = float(a.min()), float(a.max())
                if mx == mn:
                    return np.zeros_like(a)
                return (a - mn) / (mx - mn)

            pred_n = _norm(pred)
            gt_n = _norm(gt)

            # Main scatter: filled markers, no edge, moderate alpha to show density
            ax.scatter(pred_n, gt_n,
                       s=12, alpha=0.45,
                       c=SCATTER_FACE,
                       edgecolors='none')

            # Diagonal reference line (black dashed)
            ax.plot([0, 1], [0, 1], '--',
                    color='black', lw=0.9, alpha=0.7)

            srcc = m_res.get('srcc', float('nan'))
            plcc = m_res.get('plcc', float('nan'))
            ax.set_title(
                f"{bench_name}\nSRCC={srcc:.4f}  PLCC={plcc:.4f}",
                fontsize=10, color='black', pad=6)
            ax.set_xlabel('Pred (norm)', fontsize=9, color='black')
            ax.set_ylabel('GT (norm)', fontsize=9, color='black')
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            ax.grid(True, alpha=0.35, linestyle=':', color='black', lw=0.5)
            ax.tick_params(labelsize=8, colors='black')
            for spine in ax.spines.values():
                spine.set_color('black')
                spine.set_linewidth(0.8)

        # Hide unused subplots
        for idx in range(n, nrows * ncols):
            r, c = divmod(idx, ncols)
            axes[r][c].axis('off')

        # fig.suptitle(
        #     f"Leaderboard vs GT  -  method={mkey}  -  {bench_dir_name}",
        #     fontsize=13, color='black', y=0.995, fontweight='semibold')
        fig.tight_layout(rect=(0, 0, 1, 0.97))

        out_path = os.path.join(
            output_dir, f"scatter_{bench_dir_name}_{mkey}.png")
        fig.savefig(out_path, dpi=160, facecolor='white',
                    bbox_inches='tight')
        plt.close(fig)
        print(f"[plot][{mkey}] Saved: {out_path}")


def plot_scatter_selected(specs, method='lsqr', output_dir=None,
                          output_name='scatter_selected',
                          title=None, ncols=None):
    """
    Plot a selected set of benchmarks (across directories, in a given order, with custom display names).

    :param specs: list of (display_name, bench_dir)
                  - display_name: title shown on the subplot
                  - bench_dir:    result directory of the benchmark (with batch_log.jsonl and *_resolved.json)
    :param method: 'lsqr' / 'elo' / 'winrate'
    :param output_dir: output directory; None uses the script directory
    :param output_name: output file stem (without extension)
    :param title: figure title; None uses the default
    :param ncols: columns per row; None defaults to len(specs) (single row)
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib import rcParams
    except ImportError as e:
        print(f"[plot-selected] matplotlib is not installed, skipping ({e})")
        return

    rcParams['font.family'] = 'serif'
    rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'serif']
    rcParams['mathtext.fontset'] = 'stix'
    rcParams['axes.unicode_minus'] = False
    # Embed fonts as TrueType in PDFs (not Type3 / bitmaps) for paper typesetting
    rcParams['pdf.fonttype'] = 42
    rcParams['ps.fonttype'] = 42

    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(output_dir, exist_ok=True)

    # Load pred/gt and metrics for each benchmark
    plot_items = []
    for display_name, bench_dir in specs:
        jsonl_file = os.path.join(bench_dir, "batch_log.jsonl")
        resolved_files = glob.glob(os.path.join(bench_dir, "*_resolved.json"))
        if not os.path.exists(jsonl_file) or not resolved_files:
            print(f"[plot-selected][{display_name}] Missing batch_log.jsonl or *_resolved.json, skipping: {bench_dir}")
            continue

        gt_scores = load_gt_scores(resolved_files[0])
        ratings_dict, _, _ = calculate_global_scores(jsonl_file, gt_scores=gt_scores, incremental_step=0)
        ratings = (ratings_dict or {}).get(method)
        if not ratings:
            print(f"[plot-selected][{display_name}] No ratings for method {method}, skipping")
            continue

        common_ids = sorted(set(ratings.keys()) & set(gt_scores.keys()))
        if len(common_ids) < 2:
            print(f"[plot-selected][{display_name}] Not enough common IDs, skipping")
            continue

        pred = np.array([ratings[v] for v in common_ids], dtype=np.float64)
        gt = np.array([gt_scores[v] for v in common_ids], dtype=np.float64)
        m_res = calc_srcc_plcc(ratings, gt_scores) or {}
        plot_items.append((display_name, pred, gt, m_res))

    if not plot_items:
        print("[plot-selected] No benchmark to plot")
        return

    n = len(plot_items)
    if ncols is None:
        ncols = n
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(3.2 * ncols, 3.3 * nrows),
                             squeeze=False,
                             facecolor='white')

    SCATTER_FACE = '#D9702E'   # warm orange (marker fill)

    for idx, (display_name, pred, gt, m_res) in enumerate(plot_items):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        ax.set_facecolor('white')

        def _norm(a):
            mn, mx = float(a.min()), float(a.max())
            if mx == mn:
                return np.zeros_like(a)
            return (a - mn) / (mx - mn)

        pred_n = _norm(pred)
        gt_n = _norm(gt)

        ax.scatter(pred_n, gt_n,
                   s=14, alpha=0.5,
                   c=SCATTER_FACE,
                   edgecolors='none')

        ax.plot([0, 1], [0, 1], '--',
                color='black', lw=0.9, alpha=0.7)

        srcc = m_res.get('srcc', float('nan'))
        plcc = m_res.get('plcc', float('nan'))
        ax.set_title(
            f"{display_name}\nSRCC={srcc:.4f}  PLCC={plcc:.4f}",
            fontsize=11, color='black', pad=6)
        ax.set_xlabel('Pred (norm)', fontsize=10, color='black')
        ax.set_ylabel('GT (norm)', fontsize=10, color='black')
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.35, linestyle=':', color='black', lw=0.5)
        ax.tick_params(labelsize=9, colors='black')
        for spine in ax.spines.values():
            spine.set_color('black')
            spine.set_linewidth(0.8)

    # Hide unused subplots
    for idx in range(n, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].axis('off')

    # if title is None:
    #     title = f"Leaderboard vs GT  -  method={method}"
    fig.suptitle(title, fontsize=13, color='black',
                 y=0.995, fontweight='semibold')
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    # Save as PDF (vector, for papers) and also a PNG for quick preview
    pdf_path = os.path.join(output_dir, f"{output_name}_{method}.pdf")
    png_path = os.path.join(output_dir, f"{output_name}_{method}.png")
    fig.savefig(pdf_path, facecolor='white', bbox_inches='tight')
    fig.savefig(png_path, dpi=200, facecolor='white', bbox_inches='tight')
    plt.close(fig)
    print(f"[plot-selected] Saved: {pdf_path}")
    print(f"[plot-selected] Saved: {png_path}")


def process_single_bench(bench_dir, show_incremental=False, max_comparisons=None, expected_matches=None,
                         allow_incomplete=False):
    """
    Process a single benchmark directory.

    The directory must contain:
      - batch_log.jsonl        (pairwise comparison log)
      - <bench>_resolved.json  (ground-truth scores with absolute paths)

    :param show_incremental: print SRCC/PLCC every 200 comparisons
    :param max_comparisons: use only the first N comparisons. None uses all of them.
    Returns (bench_name, result, ratings, ground_truth), with None values on failure.
    """
    bench_name = os.path.basename(bench_dir)

    # Locate files
    jsonl_file = os.path.join(bench_dir, "batch_log.jsonl")
    resolved_files = glob.glob(os.path.join(bench_dir, "*_resolved.json"))

    if not os.path.exists(jsonl_file):
        print(f"  [{bench_name}] batch_log.jsonl not found, skipping")
        return bench_name, None, None, None

    if not resolved_files:
        print(f"  [{bench_name}] *_resolved.json not found, skipping")
        return bench_name, None, None, None

    if len(resolved_files) != 1:
        raise ValueError(f"Expected exactly one resolved annotation file in {bench_dir}")
    resolved_json = resolved_files[0]

    print(f"  [{bench_name}] Loading ground truth: {os.path.basename(resolved_json)}")
    gt_scores = load_gt_scores(resolved_json)
    # Validate the whole run before computing any optional prefix diagnostics.
    audit = comparison_coverage(jsonl_file, gt_scores, expected_matches)
    print(f"  [{bench_name}] Full log coverage: {audit['num_videos']}/{audit['expected_videos']}, "
          f"components: {audit['connected_components']}, valid comparisons: {audit['total_matches']}, "
          f"failed comparisons: {audit['failed_matches']}")
    if audit["status"] != "success":
        print(f"  [{bench_name}] Incomplete comparison graph or comparison count")
        if not allow_incomplete:
            return bench_name, None, None, None
        print(f"  [{bench_name}] DIAGNOSTIC ONLY: scoring the available subset")

    if max_comparisons is not None:
        print(f"  [{bench_name}] Computing global scores (LSQR + Elo + WinRate, at most {max_comparisons} comparisons)...")
    else:
        print(f"  [{bench_name}] Computing global scores (LSQR + Elo + WinRate)...")
    ratings_dict, num_comparisons, incremental_results = calculate_global_scores(
        jsonl_file,
        gt_scores=gt_scores,
        incremental_step=200 if show_incremental else 0,
        max_comparisons=max_comparisons)

    if not ratings_dict or ratings_dict.get('lsqr') is None:
        print(f"  [{bench_name}] Global scoring failed")
        return bench_name, None, None, None

    lsqr_ratings = ratings_dict['lsqr']
    elo_ratings = ratings_dict.get('elo') or {}
    winrate_ratings = ratings_dict.get('winrate') or {}

    # Print SRCC/PLCC every 200 comparisons
    if show_incremental and incremental_results:
        print(f"  [{bench_name}] === Incremental trend (every 200 comparisons) ===")
        print(f"  {'#Comp':<10} {'#Match':<8} {'SRCC':<10} {'PLCC':<10}")
        print(f"  {'-'*40}")
        for n_comp, res in incremental_results:
            print(f"  {n_comp:<10d} {res['count']:<8d} {res['srcc']:<10.4f} {res['plcc']:<10.4f}")
        print(f"  {'='*40}")

    print(f"  [{bench_name}] Predicted videos: {len(lsqr_ratings)}, comparisons: {num_comparisons}")

    # Debug: check ID matching
    common = set(lsqr_ratings.keys()) & set(gt_scores.keys())
    if len(common) == 0:
        # Print samples to help debugging
        pred_sample = list(lsqr_ratings.keys())[:3]
        gt_sample = list(gt_scores.keys())[:3]
        print(f"  [{bench_name}] ⚠️  0 common video_id!")
        print(f"    Predicted path example: {pred_sample}")
        print(f"    GT path example:        {gt_sample}")
        return bench_name, None, None, None

    # Compute SRCC/PLCC for each of the three methods
    result_lsqr = calc_srcc_plcc(lsqr_ratings, gt_scores)
    result_elo = calc_srcc_plcc(elo_ratings, gt_scores) if elo_ratings else None
    result_winrate = calc_srcc_plcc(winrate_ratings, gt_scores) if winrate_ratings else None

    if result_lsqr is None:
        print(f"  [{bench_name}] Not enough common IDs or undefined correlation")
        return bench_name, None, None, None

    # Assemble the final result; top-level fields hold the LSQR result for backward compatibility
    result = dict(result_lsqr)
    result['num_comparisons'] = num_comparisons
    result['full_run'] = audit
    result['status'] = audit['status']
    if max_comparisons is not None:
        prefix = comparison_coverage(jsonl_file, gt_scores, expected_matches, max_comparisons=max_comparisons)
        result['scored_prefix'] = prefix
        result['status'] = 'diagnostic'
        print(f"  [{bench_name}] Diagnostic prefix coverage: {prefix['num_videos']}/{prefix['expected_videos']}, "
              f"components: {prefix['connected_components']}")
    result['methods'] = {
        'lsqr': result_lsqr,
        'elo': result_elo,
        'winrate': result_winrate,
    }

    print(f"  [{bench_name}] Matched {result['count']}/{len(gt_scores)} videos, comparisons: {num_comparisons}")
    print(f"  [{bench_name}] [LSQR]    SRCC={result_lsqr['srcc']:.4f}  "
          f"PLCC={result_lsqr['plcc']:.4f}")
    if result_elo is not None:
        print(f"  [{bench_name}] [Elo]     SRCC={result_elo['srcc']:.4f}  "
              f"PLCC={result_elo['plcc']:.4f}")
    if result_winrate is not None:
        print(f"  [{bench_name}] [WinRate] SRCC={result_winrate['srcc']:.4f}  "
              f"PLCC={result_winrate['plcc']:.4f}")

    return bench_name, result, ratings_dict, gt_scores


METHODS = {'lsqr': 'LSQ', 'elo': 'Elo', 'winrate': 'WinRate'}


def _method_averages(results, names):
    """A missing benchmark or undefined correlation disqualifies that method's mean."""
    if not names or any(not results.get(name) or results[name]['status'] != 'success' for name in names):
        return {}
    averages = {}
    for method in METHODS:
        rows = [results[name]['methods'][method] for name in names]
        if all(rows):
            averages[method] = {
                'srcc': float(np.mean([row['srcc'] for row in rows])),
                'plcc': float(np.mean([row['plcc'] for row in rows])),
                'num_benches': len(rows),
            }
    return averages


def _domain_averages(results, config):
    """Table 1 uses two separate unweighted means, each over a fixed set of datasets."""
    # Historical configurations also used the label "paper" with an Elo sampler.
    if config.get('protocol') != 'paper' or config.get('sampler') != 'adaptive_lsq':
        return {}
    averages = {}
    for domain, names in [('in_domain', IN_DOMAIN), ('out_of_domain', OUT_OF_DOMAIN)]:
        means = _method_averages(results, names)
        if not means:
            continue
        if all(results[name]['count'] == PAPER_COUNTS[name]
               and results[name]['num_comparisons'] == 5 * PAPER_COUNTS[name] for name in names):
            averages[domain] = means
    return averages


def process_all_benches(all_bench_dir, bench_filter=None, show_incremental=False,
                        max_comparisons=None, plot=False, plot_method='lsqr', allow_incomplete=False):
    """
    Process every benchmark sub-directory under all_bench_dir.

    :param bench_filter: optional comma-separated benchmark names (e.g. "LIVE-VQC,Konvid-1k");
                         only matching benchmarks are processed. None processes all.
    :param show_incremental: print SRCC/PLCC every 200 comparisons
    :param max_comparisons: use only the first N comparisons. None uses all of them.
    :param plot: whether to generate scatter plots
    :param plot_method: method used for plotting, 'lsqr' / 'elo' / 'winrate' / 'all'
    """
    print("=" * 100)
    print(f"All-Bench Correlation (SRCC / PLCC)")
    print(f"Directory: {all_bench_dir}")
    if bench_filter:
        print(f"Benchmark filter: {bench_filter}")
    if max_comparisons is not None:
        print(f"Max comparisons: {max_comparisons}")
    print("=" * 100)

    filter_set = None
    if bench_filter:
        filter_set = set(b.strip() for b in bench_filter.split(','))

    # Include requested benchmarks even when failed workers produced no logs.
    root = Path(all_bench_dir)
    config_path, summary_path = root / "eval_config.json", root / "summary.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    override = config.get("max_loops_override")
    short_run = override is not None and (override != BATCHES or config.get("sampler") != "adaptive_lsq")
    diagnostic = allow_incomplete or max_comparisons is not None or short_run
    available = set(config.get("benches", []))
    if not available:
        available = {p.name for p in root.iterdir() if (p / "batch_log.jsonl").is_file()}
    if filter_set and not filter_set <= available:
        raise ValueError(f"Unknown benchmarks: {sorted(filter_set - available)}")
    bench_dirs = [str(root / name) for name in sorted(filter_set or available)]
    if not bench_dirs:
        print("No benchmarks found")
        return False

    print(f"Found {len(bench_dirs)} benchmarks: "
          f"{', '.join(os.path.basename(d) for d in bench_dirs)}")
    print()

    all_results = {}
    bench_cache = {}  # {bench_name: (ratings_dict, gt_scores)} reused for plotting
    for bench_dir in bench_dirs:
        bench_name = os.path.basename(bench_dir)
        run_status = summary.get("results", {}).get(bench_name, {}).get("status")
        if run_status and run_status != "success" and not allow_incomplete:
            print(f"  [{bench_name}] Run status: {run_status}. Excluding it from scoring.")
            all_results[bench_name] = None
            continue
        expected = config.get("schedule", {}).get(bench_name, {}).get("comparisons")
        bench_name, result, ratings_dict, gt_scores = process_single_bench(
            bench_dir, show_incremental=show_incremental,
            max_comparisons=max_comparisons, expected_matches=expected, allow_incomplete=allow_incomplete)
        if result is not None:
            if run_status and run_status != "success":
                result["status"] = "incomplete"
            elif diagnostic and result["status"] == "success":
                result["status"] = "diagnostic"
        all_results[bench_name] = result
        if ratings_dict is not None and gt_scores is not None:
            bench_cache[bench_name] = (ratings_dict, gt_scores)
        print()

    domain_averages, legacy_averages = {}, {}
    if diagnostic:
        print("Diagnostic run. Benchmark averages are disabled.")
    elif config.get("protocol") == "paper":
        domain_averages = _domain_averages(all_results, config)
        if not domain_averages:
            print("No complete Table 1 group with the adaptive LSQ sampler and 5N comparisons.")
    elif config.get("protocol") in (None, "legacy", "original"):
        # Keep the previous summary interface for historical runs.
        legacy_averages = _method_averages(all_results, list(all_results))
    else:
        print("Custom evaluation. Reporting individual datasets only.")

    for method, label in METHODS.items():
        print(f"\n{label} scores (raw Pearson PLCC)")
        print(f"{'Bench':<22} {'SRCC':<10} {'PLCC':<10} {'#Matched':<10} {'#Comparisons':<14} {'SRCC p-val':<14}")
        for bench_name, result in all_results.items():
            if result is None:
                print(f"{bench_name:<22} FAILED")
                continue
            row = result['methods'][method]
            if row is None:
                print(f"{bench_name:<22} N/A")
                continue
            p_text = f"{row['srcc_p']:.6e}" if row['srcc_p'] is not None else "N/A"
            print(f"{bench_name:<22} {row['srcc']:<10.4f} {row['plcc']:<10.4f} "
                  f"{row['count']:<10d} {result['num_comparisons']:<14d} {p_text:<14}")
        for group, averages in [('In-domain', domain_averages.get('in_domain', {})),
                                ('Out-of-domain', domain_averages.get('out_of_domain', {})),
                                ('Legacy', legacy_averages)]:
            if method in averages:
                mean = averages[method]
                title = f"{group} mean ({mean['num_benches']})"
                print(f"{title:<22} {mean['srcc']:<10.4f} {mean['plcc']:<10.4f}")

    # ====================== Save result JSON ======================
    # Saved next to the script (the result directory may be read-only)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    bench_dir_name = root.resolve().name
    suffix = "_diagnostic" if diagnostic else ""
    output_path = os.path.join(script_dir, f"correlation_results_{bench_dir_name}{suffix}.json")
    save_data = {
        "all_bench_dir": str(all_bench_dir),
        "protocol": config.get("protocol", "legacy"),
        "sampler": config.get("sampler"),
        "plcc_definition": "raw_pearson",
        "diagnostic": diagnostic,
        "allow_incomplete": allow_incomplete,
        "max_comparisons": max_comparisons,
        "path_replace_rules": [[old, new] for old, new in PATH_REPLACE_RULES],
        "results": {},
    }
    for bench_name, result in all_results.items():
        if result is not None:
            save_data["results"][bench_name] = result
        else:
            save_data["results"][bench_name] = {"status": "failed"}

    if domain_averages:
        save_data["domain_averages"] = domain_averages
    if legacy_averages:
        save_data["average"] = legacy_averages["lsqr"]
        save_data["method_averages"] = legacy_averages

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(save_data, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"\nResults saved to: {output_path}")

    # ====================== Scatter plots ======================
    if plot:
        print("\n[plot] Generating scatter plots ...")
        plot_scatter_all_benches(all_results, all_bench_dir,
                                 method=plot_method,
                                 bench_cache=bench_cache)
    return all(result is not None for result in all_results.values())


# ============================================================================
# Main
# ============================================================================
if __name__ == "__main__":
    import argparse

    default_dir = "."

    parser = argparse.ArgumentParser(description="Compute SRCC/PLCC for all benchmarks in an evaluation result directory")
    parser.add_argument("all_bench_dir", nargs="?", default=default_dir,
                        help="Evaluation result directory (RESULT_BASE of eval_bench.sh)")
    parser.add_argument("--bench", "-b", type=str, default=None,
                        help="Only process the given benchmarks, comma-separated, e.g. LIVE-VQC,Konvid-1k")
    parser.add_argument("--incremental", "-i", action="store_true", default=False,
                        help="Print SRCC/PLCC every 200 comparisons")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Diagnose incomplete historical logs using their valid subset, without benchmark averages")
    parser.add_argument("--max-comparisons", "-n", type=int, default=None,
                        help="Diagnose the first N valid comparisons without reporting benchmark averages")
    parser.add_argument("--plot", "-p", action="store_true", default=False,
                        help="Generate predicted-leaderboard vs ground-truth scatter plots (PNG)")
    parser.add_argument("--plot-method", type=str, default='lsqr',
                        choices=['lsqr', 'elo', 'winrate', 'all'],
                        help="Method used for plotting, default lsqr; 'all' draws one figure per method")
    args = parser.parse_args()

    if not os.path.isdir(args.all_bench_dir):
        print(f"Error: directory does not exist: {args.all_bench_dir}")
        sys.exit(1)

    if args.max_comparisons is not None and args.max_comparisons < 1:
        parser.error("--max-comparisons must be positive")
    ok = process_all_benches(
        args.all_bench_dir, bench_filter=args.bench, show_incremental=args.incremental,
        max_comparisons=args.max_comparisons, plot=args.plot, plot_method=args.plot_method,
        allow_incomplete=args.allow_incomplete,
    )
    sys.exit(0 if ok else 1)
