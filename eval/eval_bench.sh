#!/usr/bin/env bash
# Usage: bash eval/eval_bench.sh <checkpoint> [bench ...]  or  bash eval/eval_bench.sh --list
# VersusQ Section 4.1: 5N comparisons in 50 adaptive batches.
# Set EVAL_SEED to control pair sampling. MAX_LOOPS_OVERRIDE is for short smoke tests.
set -euo pipefail

export VERSUSQ_ROOT="${VERSUSQ_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# A shell previously used for training may point at an unrelated rollout manifest.
unset VERSUSQ_VLLM_PLUGIN
unset MOTION_MANIFEST MOTION_MLP_STATE MOTION_FEATURE_DIR
export WANDB_MODE=disabled
export VIDEO_MAX_PIXELS="${VIDEO_MAX_PIXELS:-786432}"
export VIDEO_MIN_PIXELS="${VIDEO_MIN_PIXELS:-147456}"
export FRAMES="${FRAMES:-16}"
if [ "$FRAMES" = auto ]; then
    unset FPS_MIN_FRAMES FPS_MAX_FRAMES
elif [[ "$FRAMES" =~ ^[1-9][0-9]*$ ]] && (( FRAMES % 2 == 0 )); then
    export FPS_MIN_FRAMES="$FRAMES" FPS_MAX_FRAMES="$FRAMES"
else
    echo "FRAMES must be a positive even integer or auto" >&2
    exit 1
fi
export USE_MOTION_ENCODER=true MOTION_FRAME_SIZE=224 MOTION_TOKEN_ID=151669 MOTION_MAX_FRAMES=64
export MARGIN_REGRESSION_MLP_HIDDEN=2048 MOTION_FEATURE_STRICT=1

# Run every step with the same interpreter. Python handles paths, JSON and exit codes
# without shell interpolation, even if a directory contains spaces or quotes.
exec "${EVAL_PY_BIN:-python3}" - "$@" <<'PYTHON'
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

env = os.environ
root = Path(env["VERSUSQ_ROOT"]).resolve()
scripts = root / "eval"
sys.path.insert(0, str(scripts))
from paper_protocol import BATCHES, IN_DOMAIN, OUT_OF_DOMAIN, batch_sizes

data = Path(env.get("DATA_ROOT", root / "data")).resolve()
videos = Path(env.get("DATASETS_DIR", root / "datasets")).resolve()
cache = Path(env.get("MOTION_FEATURE_BASE_DIR", data / "slowfast_features")).resolve()
source = env.get("SLOWFAST_SOURCE", "checkpoint")
seed = int(env.get("EVAL_SEED", "42"))
override = int(env["MAX_LOOPS_OVERRIDE"]) if env.get("MAX_LOOPS_OVERRIDE") else None
tie_threshold = 0.2

# Annotation file, video folder and path matcher. Only the seven Table 1 sets run by default.
benchmarks = {
    "LSVQ": ("LSVQ/LSVQ_whole_test_ds_score.json", "LSVQ-videos", "direct"),
    "LSVQ_1080p": ("LSVQ/LSVQ_whole_test_1080p_ds_score.json", "LSVQ-videos", "direct"),
    "Konvid-1k": ("test_json_files/Konvid-1k_total_ds_score.json", "KoNViD", "konvid"),
    "LIVE-VQC": ("test_json_files/LIVE-VQC_total_ds_score.json", "LIVE-VQC", "filename"),
    "LIVE-YT-Gaming": ("test_json_files/LIVE-YT-Gaming_total_score.json", "LIVE-YT-Gaming", "filename"),
    "Waterloo_IVC_4K": ("test_json_files/Waterloo_IVC_4K_total_score.json", "WaterlooIVC4K", "waterloo"),
    "VDPVE": ("test_json_files/VDPVE_train_score.json", "VDPVE", "filename"),
    "CGVDS": ("test_json_files/CGVDS_total_score.json", "CGVDS", "filename"),
    "live_hfr": ("test_json_files/live_hfr_total_score.json", "LIVE-HFR-master", "filename"),
}

parser = argparse.ArgumentParser(prog="bash eval/eval_bench.sh")
parser.add_argument("checkpoint", type=Path, nargs="?")
parser.add_argument("benches", nargs="*")
parser.add_argument("-l", "--list", action="store_true")
args = parser.parse_args()
if env.get("EVAL_PROTOCOL", "paper") != "paper":
    parser.error("Only the paper schedule is supported. Unset EVAL_PROTOCOL.")
if source not in ("pytorchvideo", "checkpoint"):
    parser.error("SLOWFAST_SOURCE must be pytorchvideo or checkpoint")
if override is not None and not 1 <= override <= BATCHES:
    parser.error(f"MAX_LOOPS_OVERRIDE must be between 1 and {BATCHES}")
defaults = list(IN_DOMAIN + OUT_OF_DOMAIN)
selected = args.benches or defaults
if len(set(selected)) != len(selected) or not set(selected) <= benchmarks.keys():
    parser.error("Unknown or duplicate benchmark. Use --list for valid names.")

protocol = "paper" if env["FRAMES"] == "16" and source == "checkpoint" else "custom"
env["VERSUSQ_PAPER_EVAL"] = "1" if protocol == "paper" else "0"
schedule = {}
for name in (benchmarks if args.list else selected):
    annotation, folder, matcher = benchmarks[name]
    try:
        count = len(json.loads((data / annotation).read_text(encoding="utf-8"))["annotations"])
        sizes = batch_sizes(count)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Invalid annotations for {name}: {exc}")
    # A short run is a prefix of the same stream. Preserve the full expected
    # count so connectivity alone can never qualify a smoke test for metrics.
    loops = override or BATCHES
    schedule[name] = {"num_videos": count, "batch_sizes": sizes, "max_loops": loops,
                      "comparisons": sum(sizes), "requested_comparisons": sum(sizes[:loops])}
    if args.list:
        print(f"{name}  {count} videos, {sum(sizes)} pairs in {BATCHES} batches, "
              f"folder={folder}, default={name in defaults}")
if args.list:
    sys.exit(0)
if args.checkpoint is None or not args.checkpoint.is_dir():
    parser.error("Specify an existing checkpoint directory")

timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
result = Path(env.get("RESULT_BASE", root / "results" / f"versusq_{timestamp}")).resolve()
result.mkdir(parents=True, exist_ok=True)
if any(result.iterdir()):
    parser.error(f"RESULT_BASE must be empty. Refusing to mix evaluations in {result}")

from calc_correlation import comparison_coverage, load_gt_scores

config = {
    "checkpoint": str(args.checkpoint.resolve()),
    "base_model": env.get("BASE_MODEL", "Qwen/Qwen3-VL-4B-Instruct"),
    "timestamp": timestamp,
    "protocol": protocol,
    "sampler": "adaptive_lsq",
    "score_recovery": "zero_mean_lsq",
    "slowfast_source": source,
    "feature_base_dir": str(cache),
    "seed": seed,
    "tie_threshold": tie_threshold,
    "frames": "auto" if env["FRAMES"] == "auto" else int(env["FRAMES"]),
    "fps": float(env.get("FPS", "2.0")),
    "video_max_pixels": int(env["VIDEO_MAX_PIXELS"]),
    "video_min_pixels": int(env["VIDEO_MIN_PIXELS"]),
    "motion_max_frames": int(env["MOTION_MAX_FRAMES"]),
    "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
    "max_loops_override": override,
    "benches": selected,
    "schedule": {name: schedule[name] for name in selected},
}
with (result / "eval_config.json").open("x", encoding="utf-8") as f:
    json.dump(config, f, indent=2)
summary = {"checkpoint": config["checkpoint"], "timestamp": timestamp, "results": {}}
print(f"Protocol: {protocol}, seed: {seed}, results: {result}", flush=True)


def run(script, *arguments, **extra_env):
    subprocess.run([sys.executable, str(scripts / script), *map(str, arguments)],
                   check=True, env={**env, **extra_env})


for name in selected:
    annotation, folder, matcher = benchmarks[name]
    plan = schedule[name]
    work = result / name
    work.mkdir()
    resolved = work / f"{name}_resolved.json"
    log = work / "batch_log.jsonl"
    db = work / "lsq_db_batch.json"
    # Keep fixed-length paper features separate from older variable-length caches.
    feature_root = cache / "paper" if protocol == "paper" else cache / "custom" / source
    features = feature_root / f"{name}_motion_features"
    entry = {"status": "failed"}
    print(f"[{name}] {plan['requested_comparisons']} of {plan['comparisons']} comparisons", flush=True)
    try:
        run("resolve_video_paths.py", data / annotation, videos / folder, matcher, resolved)
        gt = load_gt_scores(resolved)
        if len(gt) != plan["num_videos"]:
            raise ValueError("Resolved videos do not match the scheduled count")
        encoder_args = ["--checkpoint", config["checkpoint"]] if source == "checkpoint" else []
        run("precompute_slowfast_features.py", *encoder_args,
            "--dataset", resolved, "--output_dir", features,
            "--motion_frame_size", env["MOTION_FRAME_SIZE"], "--motion_max_frames", env["MOTION_MAX_FRAMES"],
            "--num_io_workers", 4, "--num_gpus", 0, "--skip_existing")
        try:
            run("pairwise_eval.py", "--model_path", config["checkpoint"],
                "--base_model_path", config["base_model"], "--db_path", db, "--log_path", log,
                "--target_json_file", resolved,
                "--max_loops", plan["max_loops"], "--tie_threshold", tie_threshold,
                "--seed", seed, MOTION_FEATURE_DIR=str(features))
        finally:
            entry = comparison_coverage(log, gt, plan["comparisons"])
        if not entry["failed_matches"] and entry["total_matches"] == plan["requested_comparisons"]:
            if plan["max_loops"] < BATCHES:
                entry["status"] = "partial"
            ratings = json.loads(db.read_text(encoding="utf-8"))["ratings"]["quality"]
            values = [row["rating"] for row in ratings.values()]
            if not values or sum(row["match_count"] for row in ratings.values()) != 2 * entry["total_matches"]:
                raise ValueError("Inconsistent rating database and comparison log")
            entry.update(avg_rating=round(sum(values) / len(values), 2),
                         min_rating=round(min(values), 2), max_rating=round(max(values), 2))
    except (OSError, subprocess.CalledProcessError, KeyError, ValueError) as exc:
        entry.update(status="failed", reason=str(exc))
    summary["results"][name] = entry
    print(f"[{name}] {entry}", flush=True)
    (result / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

if any(row["status"] not in ("success", "partial") for row in summary["results"].values()):
    sys.exit(f"Failed or incomplete evaluation. See {result / 'summary.json'}")
if any(row["status"] == "partial" for row in summary["results"].values()):
    print("Smoke test only. Short runs are ineligible for benchmark metrics.")
PYTHON
