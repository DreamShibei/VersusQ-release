"""
VersusQ multi-GPU inference with adaptive sampling and zero-mean least squares.

Each GPU runs an independent worker process that:
  1. Loads the full model (with regression head) via HuggingFace
  2. For each video pair:
     a. Generates <think>...</think><answer> using model.generate() (stops at <answer>)
     b. Appends placeholder "0" after <answer>
     c. Forward pass prompt + generated tokens to get hidden states
     d. Applies regression head to get scalar score
  3. Returns results to the main process

The default schedule has exactly 5N pairs over 50 batches.

Usage:
    python eval/pairwise_eval.py \
        --model_path /path/to/checkpoint \
        --base_model_path /path/to/base/model \
        --db_path lsq_db.json \
        --log_path batch_log.jsonl \
        --target_json_file test_500.json

Rationale faithfulness ablation
-------------------------------
To test whether the regression head really depends on the generated rationale, first do a
reference run that records both the match schedule and the rationales:

    ... --cot_mode generated --dump_pairs pairs.jsonl --dump_cot cot.jsonl

Then score the same pairs using the recorded rationales and a chosen intervention.

    ... --pair_list pairs.jsonl --cot_source cot.jsonl --cot_mode shuffled

Use `--cot_mode replay` first to compare replayed margins with the reference run.
For plain text rationales, use `--canonicalize_cot` in all conditions, including the reference.
"""

import json
import hashlib
import math
import os
import random
import re
import time
import argparse
from datetime import datetime
from typing import List, Dict, Any, Optional
from multiprocessing import get_context
from queue import Empty

if __package__:
    from .paper_protocol import BATCHES, batch_sizes, discrete_outcome, sample_pairs, solve_margins
else:
    from paper_protocol import BATCHES, batch_sizes, discrete_outcome, sample_pairs, solve_margins

# ==========================================
# 0. Constants
# ==========================================
TARGET_JSON_FILE = os.environ.get("TARGET_JSON_FILE", "")  # overridden by --target_json_file
FRAMES_BASE_PATH = os.environ.get("FRAMES_BASE_PATH", "")  # video root; the evaluation script passes absolute paths

DEFAULT_DIM_KEY = "quality"
DIMENSION_DISPLAY = "Overall Video Quality"

SYSTEM_PROMPT = "You are a helpful and harmless assistant."

USER_TEMPLATE_TPL = (
    "Here are two {} videos.\n"
    "Video 1: <video>\n"
    "Video 2: <video>\n"
    "Please evaluate the visual quality difference between these two videos "
    "on the dimension of {}.\n"
    "Each video has a quality score ranging from 1 to 5. "
    "Output the score difference (Video 1 minus Video 2) as a single number. "
    "The result ranges from -4 to 4, where a positive value means Video 1 is better "
    "and a negative value means Video 2 is better."
)


def get_video_type_desc(category):
    if not category:
        return "video"
    c = category.lower()
    if "landscape" in c and "people" in c:
        return "real cinematic landscape with people"
    if "no-people" in c:
        return "real cinematic no-people"
    return "video"


# ==========================================
# 1. Utility functions
# ==========================================
def save_json(path, data):
    parent_dir = os.path.dirname(path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False, allow_nan=False)
    os.replace(tmp_path, path)


def append_log(log_path, entries):
    if not entries:
        return
    os.makedirs(os.path.dirname(log_path) or '.', exist_ok=True)
    with open(log_path, 'a', encoding='utf-8') as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")


# ==========================================
# 1.5 Rationale (CoT) intervention
# ==========================================
# These utilities support the faithfulness ablation: keep the video pair, the
# checkpoint and the match schedule fixed, and change *only* the rationale that
# the regression head conditions on. If the margin were decoupled from the
# rationale, every mode below would score the same as `generated`.
COT_MODES = ('generated', 'replay', 'empty', 'generic', 'shuffled', 'swapped', 'truncate')

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
TRAILING_COMPLETION_MARKERS = ('<|im_end|>', '<|endoftext|>')

DEFAULT_GENERIC_COT = (
    "Both videos are ordinary recordings showing a normal scene under typical capture "
    "conditions. Each of them has its own strengths and weaknesses in sharpness, exposure, "
    "noise and compression. Taking all of these factors into account, the two videos are "
    "broadly comparable in overall perceptual quality."
)

# Ordered so that the case-sensitive patterns run before the case-insensitive one.
_ROLE_SWAPS = [
    (re.compile(r'\bVideo\s*1\b'), 'Video 1', re.compile(r'\bVideo\s*2\b'), 'Video 2'),
    (re.compile(r'\bvideo\s*1\b'), 'video 1', re.compile(r'\bvideo\s*2\b'), 'video 2'),
    (re.compile(r'\bthe first video\b', re.I), 'the first video',
     re.compile(r'\bthe second video\b', re.I), 'the second video'),
]


def pair_key(task):
    """Stable identifier for an ordered video pair (order matters: it sets the margin sign)."""
    return f"{task['dim_key']}|{task['video_a']['id']}|{task['video_b']['id']}"


def cot_lookup_key(task, key_mode='pair'):
    """Return the key used to join a fixed pair schedule with its generated rationale."""
    if key_mode == 'task_id':
        task_id = task.get('task_id')
        if not task_id:
            raise KeyError("cot key mode 'task_id' requires task['task_id']")
        return task_id
    return pair_key(task)


def extract_think_body(completion):
    m = THINK_RE.search(completion)
    return m.group(1) if m else None


def extract_rationale_body(completion):
    """Extract rationale text from tagged or legacy plain-text completions.

    Some checkpoints emit a plain rationale followed by ``<|im_end|>`` instead
    of the SFT-time ``<think>...</think><answer>`` schema. Treat the plain text
    before ``<answer>`` (if present) as the rationale and remove terminal chat
    markers before rebuilding a canonical completion.
    """
    body = extract_think_body(completion)
    if body is not None:
        return body.strip()

    body = completion.split('<answer>', 1)[0].strip()
    changed = True
    while changed:
        changed = False
        for marker in TRAILING_COMPLETION_MARKERS:
            if body.endswith(marker):
                body = body[:-len(marker)].strip()
                changed = True
    if body.startswith('<think>'):
        body = body[len('<think>'):].lstrip()
    if body.endswith('</think>'):
        body = body[:-len('</think>')].rstrip()
    return body


def canonicalize_cot_completion(completion):
    """Build the training-compatible prefix ``<think>body</think><answer>``.

    The regression placeholder ``0`` is appended later, so this function must
    end exactly at the opening ``<answer>`` tag and must not include an
    ``<|im_end|>`` token before it.
    """
    body = extract_rationale_body(completion)
    return f"<think>\n{body}\n</think>\n<answer>"


def replace_think_body(completion, new_body):
    m = THINK_RE.search(completion)
    if m is None:
        return completion
    return completion[:m.start(1)] + new_body + completion[m.end(1):]


def swap_video_roles(text):
    """Rewrite the rationale so it argues for the opposite ordering.

    Sentinels let both directions be swapped in one pass; leading capitalisation is carried
    over so the perturbed rationale stays as well-formed as the original.
    """

    def _sub(pattern, sentinel, s):
        # Encode whether the match was capitalised, so it can be restored on the replacement.
        return pattern.sub(lambda m: sentinel.format('U' if m.group(0)[:1].isupper() else 'l'), s)

    def _restore(s, sentinel, replacement):
        for case in ('U', 'l'):
            cased = replacement[0].upper() + replacement[1:] if case == 'U' else replacement
            s = s.replace(sentinel.format(case), cased)
        return s

    out = text
    for i, (re_a, str_a, re_b, str_b) in enumerate(_ROLE_SWAPS):
        sent_a, sent_b = '\x00A%d{}\x00' % i, '\x00B%d{}\x00' % i
        out = _sub(re_a, sent_a, out)
        out = _sub(re_b, sent_b, out)
        out = _restore(out, sent_a, str_b)
        out = _restore(out, sent_b, str_a)
    return out


def truncate_body(body, ratio):
    if ratio <= 0:
        return ''
    if ratio >= 1:
        return body
    sentences = [s for s in re.split(r'(?<=[.!?])\s+', body.strip()) if s]
    if not sentences:
        return ''
    keep = max(1, math.ceil(len(sentences) * ratio))
    return ' '.join(sentences[:keep])


def load_cot_source(path):
    """Load rationales dumped by a previous `--cot_mode generated --dump_cot` run."""
    cot_map = {}
    if not path:
        return cot_map
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get('key') and rec.get('completion'):
                cot_map[rec['key']] = rec['completion']
    return cot_map


def build_donor_map(cot_map, seed):
    """Assign each pair the rationale of a different pair (a derangement, so no fixed points).

    A cyclic shift of a seeded shuffle is deterministic across worker processes, so every
    worker builds the identical mapping without the main process shipping it over.
    """
    keys = sorted(cot_map)
    if len(keys) < 2:
        raise ValueError('Shuffling requires at least two distinct rationale keys')
    bodies = {key: extract_think_body(text) for key, text in cot_map.items()}
    if any(body is None for body in bodies.values()):
        raise ValueError('Missing <think> tags in donor rationales. Use --canonicalize_cot for plain text.')
    shuffled = keys[:]
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    return {
        k: bodies[shuffled[(i + 1) % n]]
        for i, k in enumerate(shuffled)
    }


def apply_cot_intervention(completion, mode, key, cot_cfg):
    """Return the completion with its <think> body replaced according to `mode`."""
    if mode == 'replay':
        return completion
    body = extract_think_body(completion)
    if body is None:
        raise ValueError('Missing <think> tags for intervention. Use --canonicalize_cot for plain text.')
    if mode == 'empty':
        new_body = '\n'
    elif mode == 'generic':
        new_body = '\n' + cot_cfg['generic_text'] + '\n'
    elif mode == 'shuffled':
        new_body = cot_cfg['donor_map'][key]
    elif mode == 'swapped':
        new_body = swap_video_roles(body)
    elif mode == 'truncate':
        new_body = '\n' + truncate_body(body, cot_cfg['truncate_ratio']) + '\n'
    else:
        raise ValueError(f'Unknown cot_mode: {mode}')
    return replace_think_body(completion, new_body)


# ==========================================
# 1.6 Pair schedule (replay the same matches across conditions)
# ==========================================
def dump_pair_schedule(path, loop_idx, tasks):
    append_log(path, [{"loop": loop_idx, "tasks": tasks}])


def load_pair_schedule(path):
    schedule = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            schedule.append(rec['tasks'])
    return schedule


# ==========================================
# 2. Video pool
# ==========================================
def load_video_pool():
    """Keep labels out of sampling, prompts, worker tasks and replay files."""
    with open(TARGET_JSON_FILE, encoding='utf-8') as f:
        annotations = json.load(f)['annotations']
    ids = [ann['image_id'] for ann in annotations]
    if any(not isinstance(name, str) or not name.strip() for name in ids) or len(set(ids)) != len(ids):
        raise ValueError("Video IDs must be nonempty and unique")
    return [{'id': name, 'path': name} for name in ids]


def get_video_path(video_info):
    video_id = video_info.get('id', '')
    if not video_id:
        return None
    if video_id.startswith('/'):
        return video_id
    return os.path.join(FRAMES_BASE_PATH, video_id)


# ==========================================
# 3. Sampling logic
# ==========================================
def sample_new_tasks(db_data, all_videos, batch_size, loop_idx=1, rng=random):
    ratings = db_data.get('ratings', {}).get(DEFAULT_DIM_KEY, {})
    pairs = sample_pairs([video['id'] for video in all_videos], ratings,
                         db_data.get('comparisons', []), batch_size, rng)

    def video(name):
        return {'id': name, 'path': name, 'rating': ratings.get(name, {}).get('rating', 0.0)}

    return [{'task_id': f'task_{loop_idx}_{i}', 'dim_key': DEFAULT_DIM_KEY, 'category': 'default',
             'video_a': video(a), 'video_b': video(b)} for i, (a, b) in enumerate(pairs)]


def update_db_with_results(db_data, result_list):
    """Update all provisional scores once per batch using accumulated valid margins."""
    comparisons = db_data.setdefault('comparisons', [])
    ratings = db_data.setdefault('ratings', {}).setdefault(DEFAULT_DIM_KEY, {})
    logs = []
    for res in result_list:
        task = res['task']
        dim = task['dim_key']
        if dim != DEFAULT_DIM_KEY:
            raise ValueError(f'Unexpected rating dimension: {dim}')
        v_a, v_b = task['video_a'], task['video_b']
        prediction = res.get("pred_value")
        if prediction is None or not math.isfinite(prediction):
            # Keep a diagnostic record, but do not create a match or influence later sampling.
            logs.append({
                "timestamp": datetime.now().isoformat(),
                "task_id": task["task_id"],
                "dim_key": dim,
                "pair_key": pair_key(task),
                "path_a": v_a["path"],
                "path_b": v_b["path"],
                "pred_value": None,
                "user_score_a": None,
                "error": res.get("error") or "Missing or non-finite prediction",
            })
            continue
        score_a = res['score_a']
        comparisons.append((v_a['id'], v_b['id'], prediction))
        for name in (v_a['id'], v_b['id']):
            ratings.setdefault(name, {'match_count': 0})['match_count'] += 1
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "task_id": task['task_id'],
            "dim_key": dim,
            "pair_key": pair_key(task),
            "video_a_id": v_a['id'],
            "video_b_id": v_b['id'],
            "path_a": v_a['path'],
            "path_b": v_b['path'],
            "user_score_a": score_a,
            "pred_value": res.get("pred_value"),
            "cot_mode": res.get("cot_mode", "generated"),
            "generated_text": res.get("generated_text", ""),
            "reason": f"hybrid_cot_regression_score={res.get('pred_value')}",
        }
        log_entry.update(res.get("debug", {}))
        logs.append(log_entry)
    for name, score in solve_margins(comparisons, ratings).items():
        ratings[name]['rating'] = score
    for entry in logs:
        if entry['pred_value'] is not None:
            entry['new_rating_a'] = ratings[entry['video_a_id']]['rating']
            entry['new_rating_b'] = ratings[entry['video_b_id']]['rating']
    db_data["last_updated"] = datetime.now().isoformat()
    return db_data, logs


# ==========================================
# 4.5 Save complete pair visualization data (frames + prompt + answer + score)
# ==========================================
def save_pair_visualization(pair_idx, task, v_a_path, v_b_path, user_prompt,
                            generated_text, pred_value, score_a, save_dir, gpu_id):
    """Save sampled frames, prompt, model answer, and scores for a comparison pair.

    Directory layout:
        save_dir/
            pair_{pair_idx:04d}/
                result.json          # complete inference result
                video_a/
                    frame_000.jpg ...
                video_b/
                    frame_000.jpg ...
    """
    try:
        import torch
        from PIL import Image
        from qwen_vl_utils import fetch_video
        pair_dir = os.path.join(save_dir, f"pair_{pair_idx:04d}")
        os.makedirs(pair_dir, exist_ok=True)

        result = {
            "pair_idx": pair_idx,
            "gpu_id": gpu_id,
            "task_id": task.get("task_id", ""),
            "category": task.get("category", ""),
            "dim_key": task.get("dim_key", ""),
            "video_a_id": task["video_a"]["id"],
            "video_b_id": task["video_b"]["id"],
            "video_a_path": v_a_path,
            "video_b_path": v_b_path,
            "video_a_rating": task["video_a"].get("rating"),
            "video_b_rating": task["video_b"].get("rating"),
            # Inference results
            "user_prompt": user_prompt,
            "generated_text": generated_text,
            "pred_value": pred_value,
            "score_a": score_a,
            "score_label": "Video1 wins" if score_a == 1 else ("Video2 wins" if score_a == -1 else "Tie"),
            "timestamp": datetime.now().isoformat(),
        }

        # Extract and save frames for both videos
        for tag, vpath in [("video_a", v_a_path), ("video_b", v_b_path)]:
            out_dir = os.path.join(pair_dir, tag)
            os.makedirs(out_dir, exist_ok=True)
            frame_files = []
            try:
                video_result, _kwargs = fetch_video(
                    {"video": vpath},
                    return_video_sample_fps=True,
                    return_video_metadata=True,
                    image_patch_size=16,
                )
                if isinstance(video_result, tuple):
                    frames_tensor, vid_meta = video_result
                else:
                    frames_tensor = video_result
                    vid_meta = {}

                if isinstance(frames_tensor, torch.Tensor):
                    frames_tensor = frames_tensor.to(torch.uint8)
                    num_frames = frames_tensor.shape[0]
                    result[f"{tag}_num_frames"] = num_frames
                    if vid_meta:
                        result[f"{tag}_fps"] = vid_meta.get("fps")
                        fi = vid_meta.get("frames_indices")
                        if fi is not None:
                            result[f"{tag}_frames_indices"] = fi.tolist() if hasattr(fi, "tolist") else list(fi)
                        result[f"{tag}_total_num_frames"] = vid_meta.get("total_num_frames")

                    for fi_idx in range(num_frames):
                        frame = frames_tensor[fi_idx]  # [C, H, W]
                        frame_np = frame.permute(1, 2, 0).cpu().numpy()
                        img = Image.fromarray(frame_np)
                        fname = f"frame_{fi_idx:03d}.jpg"
                        img.save(os.path.join(out_dir, fname), quality=95)
                        frame_files.append(fname)
                result[f"{tag}_frame_files"] = frame_files
            except Exception as e:
                result[f"{tag}_error"] = str(e)
                print(f"[Worker {gpu_id}] Failed to save frames for {tag}: {e}")

        with open(os.path.join(pair_dir, "result.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        print(f"[Worker {gpu_id}] Saved visualization for pair {pair_idx}: {pair_dir}")
    except Exception as e:
        print(f"[Worker {gpu_id}] Error saving visualization for pair {pair_idx}: {e}")


# ==========================================
# 5. Multi-GPU Worker: generate + regression in one process
# ==========================================
def build_regression_head(state, hidden_size):
    """Rebuild the SFT Linear/GELU/Dropout stack, checking every saved parameter."""
    import torch.nn as nn

    keys = sorted((k for k in state if k.endswith('.weight')), key=lambda k: int(k.split('.')[0]))
    if not keys:
        raise ValueError("No margin regression head found in checkpoint")
    layers = []
    for key in keys:
        out_dim, in_dim = state[key].shape
        if in_dim != hidden_size:
            raise ValueError(f"Unexpected regression input dimension for {key}: {in_dim} vs {hidden_size}")
        layers.append(nn.Linear(in_dim, out_dim))
        if key != keys[-1]:
            layers.extend([nn.GELU(), nn.Dropout(0.0)])
        hidden_size = out_dim
    if hidden_size != 1:
        raise ValueError("The regression head must produce one margin per pair")
    head = nn.Sequential(*layers)
    head.load_state_dict(state, strict=True)
    return head


def check_paper_inputs(encoded):
    """Qwen3-VL groups two frames per temporal patch. Check both videos."""
    frames = [2 * int(row[0]) for row in encoded['video_grid_thw']]
    motion = list(encoded.get('motion_actual_counts', []))
    if frames != [16, 16] or motion != [64, 64]:
        raise ValueError(f'Expected 16 visual frames and 64 motion tokens per video, got {frames} and {motion}')


def inference_worker(gpu_id, task_queue, result_queue, checkpoint_path, base_model_path, save_frames_dir=None,
                     save_frames_count=10, cot_cfg=None, tie_threshold=0.2):
    """Each GPU loads the full model (with regression head) and does both
    generation and regression scoring in one process.

    When `cot_cfg['mode']` is not 'generated', generation is skipped entirely: the
    rationale is taken from `cot_cfg['cot_source']` and rewritten according to the mode,
    so the only thing that differs from the reference run is the <think> content.
    """
    import sys
    import types
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    # Evaluation never uses sequence parallelism. Keep this TRL compatibility shim
    # local to the inference subprocess so importing the sampler has no global effects.
    stub = types.ModuleType('swift.trainers.sequence_parallel')
    stub.sequence_parallel = types.SimpleNamespace(world_size=1)
    sys.modules['swift.trainers.sequence_parallel'] = stub

    # gpu_id is a logical index within the caller's CUDA_VISIBLE_DEVICES mask.
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"

    cot_cfg = dict(cot_cfg or {})
    cot_mode = cot_cfg.get('mode', 'generated')
    cot_map = {}
    if cot_mode != 'generated':
        cot_map = load_cot_source(cot_cfg['cot_source'])
        if not cot_map:
            raise ValueError(f"cot_mode={cot_mode} requires a non-empty --cot_source")
        if cot_cfg.get('canonicalize', False):
            cot_map = {key: canonicalize_cot_completion(text) for key, text in cot_map.items()}
        if cot_mode == 'shuffled':
            cot_cfg['donor_map'] = build_donor_map(cot_map, cot_cfg.get('shuffle_seed', 0))
        print(f"[Worker {gpu_id}] cot_mode={cot_mode}, loaded {len(cot_map)} rationales "
              f"(generation will be skipped)")

    from swift.llm import get_model_tokenizer, InferRequest
    from swift.llm.template import get_template

    print(f"[Worker {gpu_id}] Loading model...")

    # Load the trained checkpoint through ms-swift/Transformers itself.  Loading
    # the base model and then applying a checkpoint with strict=False can silently
    # ignore renamed/prefixed parameters and produce a model different from
    # ``swift infer --model <checkpoint>``.
    use_motion = os.environ.get('USE_MOTION_ENCODER', 'false').lower() in ('true', '1', 'yes')
    if use_motion:
        os.environ['VERSUSQ_REQUIRE_MOTION_WEIGHTS'] = '1'
    checkpoint_path = os.path.realpath(checkpoint_path)
    model, tokenizer = get_model_tokenizer(
        checkpoint_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )

    # The ms-swift loader restores the two custom motion modules. Only the
    # stand-alone margin head needs to be read separately from the checkpoint.
    from swift.llm.model.model.slowfast_motion import load_motion_state
    ref = next(model.lm_head.parameters())
    target_device, target_dtype = ref.device, ref.dtype
    reg_sd = load_motion_state(checkpoint_path, '_margin_regression_head.')
    reg_head = build_regression_head(reg_sd, ref.shape[-1])
    reg_head = reg_head.to(device=target_device, dtype=target_dtype).eval()
    del reg_sd

    if use_motion:
        for name in ('slowfast_model', 'motion_mlp'):
            module = getattr(model, name, None)
            if module is None:
                raise ValueError(f"Motion encoder requested but {name} was not restored")
            module.to(device=target_device, dtype=target_dtype).requires_grad_(False)
        print(f"[Worker {gpu_id}] SlowFast and motion projector ready")
    model.eval()

    # Setup template
    model_meta = getattr(model, 'model_meta', None)
    template_type = model_meta.template if model_meta else 'qwen3-vl'
    template = get_template(template_type, tokenizer, default_system=SYSTEM_PROMPT)

    # Setup hidden state hook — store to a mutable container, not model attribute
    # IMPORTANT: Use the SAME hook target as training code (swift/trainers/mixin.py)
    # For Qwen3-VL: model.model.language_model.model (Qwen3VLDecoderModel)
    cached = {'hidden_states': None}
    backbone = None

    # Method 1: Use ms-swift's get_llm_model (same as training) if available
    try:
        from swift.llm.model.utils import get_llm_model as _get_llm_model
        model_meta = getattr(model, 'model_meta', None)
        if model_meta is not None:
            backbone = _get_llm_model(model, model_meta=model_meta, inner_backbone=True)
            print(f"[Worker {gpu_id}] Found backbone via get_llm_model: {backbone.__class__.__name__}")
    except Exception as e:
        print(f"[Worker {gpu_id}] get_llm_model failed ({e}), trying manual fallback...")

    # Method 2: Manual fallback matching the Qwen3-VL architecture
    if backbone is None:
        if hasattr(model, 'model') and hasattr(model.model, 'language_model'):
            lang_model = model.model.language_model
            backbone = lang_model.model if hasattr(lang_model, 'model') else lang_model
        elif hasattr(model, 'model') and hasattr(model.model, 'layers'):
            backbone = model.model

    if backbone is not None:
        def _cache_hook(module, args, kwargs, output):
            if isinstance(output, tuple):
                hs = output[0]
            elif hasattr(output, 'last_hidden_state') and output.last_hidden_state is not None:
                hs = output.last_hidden_state
            else:
                hs = output[0]
            cached['hidden_states'] = hs
            return output
        backbone.register_forward_hook(_cache_hook, with_kwargs=True)
        print(f"[Worker {gpu_id}] Hook registered on {backbone.__class__.__name__}")
    else:
        raise RuntimeError("Cannot find the language model backbone for margin regression")

    # --- Motion injection via pre-hook (same mechanism as training) ---
    # In training, template.register_post_encode_hook registers a pre_forward_hook on the model
    # that calls _post_encode (which computes motion embeddings via SlowFast and stores them).
    # Then in model.forward (training path), motion_embeds are injected via _inject_motion_embeds.
    #
    # For inference, we replicate this: use a pre-hook on the inner model (Qwen3VLModel)
    # to inject motion embeddings into the inputs_embeds AFTER vision encoding is done,
    # by hooking into the language_model call instead.
    #
    # Strategy: Register a hook on model.model (inner model) that intercepts the forward call.
    # After origin_forward does vision encoding and returns inputs_embeds, we inject motion.
    # BUT origin_forward is called in eval mode and does everything internally.
    #
    # Simpler approach: store motion_embeds in a mutable container. Register a post-hook on
    # the inner model's get_input_embeddings layer. After embed_tokens produces embeddings,
    # vision tokens get replaced by origin_forward, THEN language_model is called.
    # We hook into language_model's forward pre-hook to inject motion into inputs_embeds
    # right before it enters the transformer layers.
    motion_state = {'embeds': None, 'token_id': None, 'input_ids': None, 'diag_left': 5}

    # Get language_model (the transformer backbone inside Qwen3VLModel)
    inner_model = model.model  # Qwen3VLModel
    lang_model = inner_model.language_model  # Qwen3VLTextModel

    def _motion_inject_hook(module, args, kwargs):
        """Pre-hook on language_model: inject motion embeddings into inputs_embeds."""
        me = motion_state['embeds']
        mt = motion_state['token_id']
        orig_ids = motion_state['input_ids']
        ie = kwargs.get('inputs_embeds', None)
        if me is not None and orig_ids is not None and mt is not None and ie is not None:
            if orig_ids.shape[1] == ie.shape[1]:
                from swift.llm.model.model.qwen import _inject_motion_embeds
                # A generated token can share the placeholder id. Restrict injection
                # to the original prompt on both the prefill and regression passes.
                prompt_len = motion_state.get('prompt_len', orig_ids.shape[1])
                safe_ids = orig_ids
                if prompt_len < orig_ids.shape[1]:
                    safe_ids = orig_ids.clone()
                    safe_ids[:, prompt_len:] = 0
                # Only run diagnostics for the first few samples: every .item() forces a GPU sync, doing it on every forward
                # slows down the pipeline and inflates the log to millions of lines
                verbose = motion_state['diag_left'] > 0
                if verbose:
                    mask = safe_ids[0] == mt
                    n_motion = mask.sum().item()
                    before_norm = ie[0, mask].norm(dim=-1).mean().item() if mask.any() else 0
                    me_norm = me.norm(dim=-1).mean().item()
                new_ie = _inject_motion_embeds(ie, safe_ids, me, mt)
                if verbose:
                    after_norm = new_ie[0, mask].norm(dim=-1).mean().item() if mask.any() else 0
                    diff = (new_ie - ie).abs().max().item()
                    motion_state['diag_left'] -= 1
                    print(f"[Worker {gpu_id}] Motion hook: {me.shape[0]} embeds -> {n_motion} positions "
                          f"(seq={ie.shape[1]}) before_norm={before_norm:.2f} me_norm={me_norm:.2f} "
                          f"after_norm={after_norm:.2f} diff={diff:.4f}", flush=True)
                kwargs['inputs_embeds'] = new_ie
                motion_state['input_ids'] = None
            else:
                pass
        return args, kwargs

    motion_hook_handle = lang_model.register_forward_pre_hook(_motion_inject_hook, with_kwargs=True)
    print(f"[Worker {gpu_id}] Motion injection hook registered on {lang_model.__class__.__name__}")

    # Pre-compute special token ids
    placeholder_ids = tokenizer.encode('0', add_special_tokens=False)
    answer_tag_ids = tokenizer.encode('<answer>', add_special_tokens=False)

    # --- StoppingCriteria: stop when <answer> is generated (multi-token) ---
    class AnswerTagStoppingCriteria(StoppingCriteria):
        """Stop at <answer>, with decoded-text fallback for token-boundary variants."""
        def __init__(self, answer_ids, tokenizer):
            self.answer_ids = answer_ids
            self.match_len = len(answer_ids)
            self.tokenizer = tokenizer

        def __call__(self, input_ids, scores, **kwargs):
            if input_ids.shape[1] >= self.match_len:
                if input_ids[0, -self.match_len:].tolist() == self.answer_ids:
                    return True
            # Qwen tokenization can differ when a tag follows a newline. Decode
            # only a short suffix so this remains cheap during generation.
            tail_ids = input_ids[0, -max(self.match_len + 8, 16):].tolist()
            return '<answer>' in self.tokenizer.decode(
                tail_ids, skip_special_tokens=False)

    answer_stopping_criteria = StoppingCriteriaList([
        AnswerTagStoppingCriteria(answer_tag_ids, tokenizer)
    ])

    diag_count = 0
    saved_frames_total = 0  # Track how many pairs we've saved frames for across all batches
    print(f"[Worker {gpu_id}] Ready. (save_frames_dir={save_frames_dir}, save_frames_count={save_frames_count})")

    while True:
        tasks = task_queue.get()
        if tasks is None:
            break

        batch_results = []
        num_tasks = len(tasks)
        batch_start = time.time()
        for task_idx, task in enumerate(tasks):
            debug_payload = {}
            error = None
            try:
                pred_value = None
                video_type = get_video_type_desc(task.get('category', ''))
                user_content = USER_TEMPLATE_TPL.format(video_type, DIMENSION_DISPLAY)
                v_a_path = get_video_path(task['video_a'])
                v_b_path = get_video_path(task['video_b'])

                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ]
                infer_request = InferRequest(messages=messages, videos=[v_a_path, v_b_path])
                encoded = template.encode(infer_request)
                if os.environ.get('VERSUSQ_PAPER_EVAL') == '1':
                    check_paper_inputs(encoded)

                # --- SlowFast: compute motion embeddings and store in hook state ---
                cached['hidden_states'] = None
                if use_motion:
                    if diag_count < 2:
                        ids = encoded['input_ids']
                        starts = [i for i, t in enumerate(ids) if t == template.motion_token_id
                                  and (i == 0 or ids[i - 1] != t)]
                        boundaries = [ids[:i].count(template.vision_end_token_id) for i in starts]
                        counts = encoded.get('motion_actual_counts')
                        print(f"[Worker {gpu_id}] Motion counts {counts}, starts {starts}, "
                              f"preceding vision ends {boundaries}")
                    encoded = template._post_encode(model, encoded)
                    if 'motion_embeds' in encoded and encoded['motion_embeds'] is not None:
                        motion_state['embeds'] = encoded.pop('motion_embeds').to(device)
                        motion_state['token_id'] = encoded.pop('motion_token_id', template.motion_token_id)
                    else:
                        raise RuntimeError("Motion encoder enabled but no motion embeddings were produced")

                prompt_ids = torch.tensor([encoded['input_ids']], device=device)
                prompt_len = prompt_ids.shape[1]

                # Prepare visual inputs
                visual_kwargs = {}
                for key in ['pixel_values', 'pixel_values_videos', 'image_grid_thw', 'video_grid_thw']:
                    if key in encoded and encoded[key] is not None:
                        val = encoded[key]
                        if isinstance(val, torch.Tensor):
                            visual_kwargs[key] = val.to(device)
                        elif isinstance(val, list):
                            visual_kwargs[key] = torch.tensor(val, device=device)

                # --- Step 1: Obtain the think chain, ending at <answer> ---
                if cot_mode == 'generated':
                    # Motion injection happens automatically via the pre-hook on language_model.
                    # We just need to set motion_state['input_ids'] so the hook knows the full input_ids.
                    motion_state['input_ids'] = prompt_ids  # hook will use this for prefill injection
                    motion_state['prompt_len'] = prompt_len
                    with torch.no_grad():
                        generated_ids = model.generate(
                            input_ids=prompt_ids,
                            attention_mask=torch.ones_like(prompt_ids),
                            max_new_tokens=2048,
                            use_cache=True,
                            do_sample=False,
                            stopping_criteria=answer_stopping_criteria,
                            **visual_kwargs,
                        )
                    if use_motion and motion_state['input_ids'] is not None:
                        raise RuntimeError("Motion injection was skipped during generation")
                    new_token_ids = generated_ids[0, prompt_len:].tolist()
                    if cot_cfg.get('canonicalize', False):
                        raw_completion = tokenizer.decode(
                            new_token_ids, skip_special_tokens=False)
                        canonical_completion = canonicalize_cot_completion(raw_completion)
                        new_token_ids = tokenizer.encode(
                            canonical_completion, add_special_tokens=False)
                else:
                    key = cot_lookup_key(task, cot_cfg.get('key_mode', 'pair'))
                    source_completion = cot_map.get(key)
                    if source_completion is None:
                        raise KeyError(f"pair not present in --cot_source: {key}")
                    intervened = apply_cot_intervention(source_completion, cot_mode, key, cot_cfg)
                    if cot_cfg.get('canonicalize', False):
                        intervened = canonicalize_cot_completion(intervened)
                    new_token_ids = tokenizer.encode(intervened, add_special_tokens=False)

                # --- Step 2: Build sequence ending with <answer> + placeholder "0" ---
                # Since we stopped at <answer>, the generated tokens should end with answer_tag_ids.
                # Verify and append placeholder directly.
                if len(new_token_ids) >= len(answer_tag_ids) and \
                   new_token_ids[-len(answer_tag_ids):] == answer_tag_ids:
                    # Clean stop at <answer>: just append placeholder "0"
                    truncated_new = new_token_ids + placeholder_ids
                else:
                    # Fallback: search for <answer> tag (in case of eos stop before <answer>)
                    answer_tag_pos = -1
                    for j in range(len(new_token_ids) - len(answer_tag_ids), -1, -1):
                        if new_token_ids[j:j + len(answer_tag_ids)] == answer_tag_ids:
                            answer_tag_pos = j
                            break

                    if answer_tag_pos >= 0:
                        truncated_new = new_token_ids[:answer_tag_pos + len(answer_tag_ids)] + placeholder_ids
                    else:
                        # Text fallback handles contextual tokenization where the
                        # decoded completion contains <answer> but its ids do not
                        # equal tokenizer.encode('<answer>') byte-for-byte.
                        decoded_new = tokenizer.decode(
                            new_token_ids, skip_special_tokens=False)
                        answer_text_pos = decoded_new.find('<answer>')
                        if answer_text_pos >= 0:
                            prefix = decoded_new[:answer_text_pos + len('<answer>')]
                            truncated_new = tokenizer.encode(
                                prefix, add_special_tokens=False) + placeholder_ids
                        else:
                            truncated_new = new_token_ids + answer_tag_ids + placeholder_ids
                            if diag_count < 5:
                                print(f"[Worker {gpu_id}] WARNING: <answer> tag not found in generated tokens!")

                full_ids = torch.tensor(
                    [encoded['input_ids'] + truncated_new], device=device
                )

                # --- Step 3: Full forward pass to get hidden states ---
                # Set motion_state['input_ids'] again for this forward pass
                motion_state['input_ids'] = full_ids
                motion_state['prompt_len'] = prompt_len  # generated tokens beyond prompt_len may contain motion_token_id spuriously
                cached['hidden_states'] = None
                with torch.no_grad():
                    model(**{
                        'input_ids': full_ids,
                        'attention_mask': torch.ones_like(full_ids),
                        'use_cache': False,
                        'logits_to_keep': 1,
                        **visual_kwargs,
                    })

                if use_motion and motion_state['input_ids'] is not None:
                    raise RuntimeError("Motion injection was skipped during margin regression")
                cached_hs = cached['hidden_states']
                if cached_hs is None:
                    raise RuntimeError("Hidden states not cached!")

                # Take the last token's hidden state (the placeholder "0" after <answer>)
                last_hidden = cached_hs[:, -1, :]

                pred_value = reg_head(last_hidden).squeeze().item()

                if cot_cfg.get('dump_debug_fingerprints', False):
                    input_ids_cpu = full_ids[0].detach().cpu().contiguous()
                    hidden_cpu = last_hidden[0].detach().float().cpu().contiguous()
                    debug_payload = {
                        "debug_prompt_token_count": int(prompt_len),
                        "debug_rationale_token_count": int(len(new_token_ids)),
                        "debug_input_token_count": int(full_ids.shape[1]),
                        "debug_input_token_sha256": hashlib.sha256(
                            input_ids_cpu.numpy().tobytes()).hexdigest(),
                        "debug_last_hidden_sha256": hashlib.sha256(
                            hidden_cpu.numpy().tobytes()).hexdigest(),
                        "debug_last_hidden_values": hidden_cpu.tolist(),
                    }

                # Diagnostic for first few samples
                if diag_count < 5:
                    full_gen_text = tokenizer.decode(new_token_ids, skip_special_tokens=False)
                    print(f"[Worker {gpu_id} DIAG {diag_count}] FULL generated ({len(new_token_ids)} tokens): {full_gen_text[:500]}")
                    gen_text = tokenizer.decode(new_token_ids[-100:], skip_special_tokens=False)
                    trunc_text = tokenizer.decode(truncated_new[-20:], skip_special_tokens=False)
                    hs_norm = last_hidden.norm().item()
                    hs_mean = last_hidden.mean().item()
                    hs_std = last_hidden.std().item()
                    print(f"[Worker {gpu_id} DIAG {diag_count}] pred={pred_value:.4f}, "
                          f"hs_norm={hs_norm:.2f}, hs_mean={hs_mean:.6f}, hs_std={hs_std:.4f}, "
                          f"cached_hs_shape={cached_hs.shape}, "
                          f"trunc_tail=...{trunc_text}, "
                          f"gen_tail=...{gen_text[-80:]}")
                    diag_count += 1

                if not math.isfinite(pred_value):
                    raise ValueError("Non-finite margin prediction")
                score_a = discrete_outcome(pred_value, tie_threshold)

                # Decode full generated text (COT reasoning)
                generated_text = tokenizer.decode(new_token_ids, skip_special_tokens=False) if new_token_ids else ""

            except Exception as e:
                print(f"[Worker {gpu_id}] Error on task {task.get('task_id', '?')}: {e}")
                import traceback; traceback.print_exc()
                error = f"{type(e).__name__}: {e}"
                pred_value = None
                score_a = None
                generated_text = ""

            batch_results.append({
                "task": task,
                "score_a": score_a,
                "pred_value": float(pred_value) if pred_value is not None else None,
                "generated_text": generated_text,
                "cot_mode": cot_mode,
                "debug": debug_payload,
                "error": error,
            })

            # --- Save visualization data (frames + prompt + answer + score) for first N pairs ---
            if error is None and save_frames_dir and saved_frames_total < save_frames_count:
                global_pair_idx = gpu_id * save_frames_count + saved_frames_total
                save_pair_visualization(
                    pair_idx=global_pair_idx,
                    task=task,
                    v_a_path=v_a_path,
                    v_b_path=v_b_path,
                    user_prompt=user_content,
                    generated_text=generated_text,
                    pred_value=float(pred_value) if pred_value is not None else None,
                    score_a=score_a,
                    save_dir=save_frames_dir,
                    gpu_id=gpu_id,
                )
                saved_frames_total += 1

            # Progress: print every 5 tasks or at the last one
            if (task_idx + 1) % 5 == 0 or task_idx == num_tasks - 1:
                elapsed = time.time() - batch_start
                speed = (task_idx + 1) / elapsed if elapsed > 0 else 0
                remaining = (num_tasks - task_idx - 1) / speed if speed > 0 else 0
                print(f"[Worker {gpu_id}] {task_idx + 1}/{num_tasks} "
                      f"({elapsed:.1f}s, {speed:.2f} it/s, ETA {remaining:.0f}s)", flush=True)

        result_queue.put((gpu_id, batch_results))

    print(f"[Worker {gpu_id}] Shutdown.")


# ==========================================
# 6. Main loop
# ==========================================
def collect_results(workers, result_queue, chunks, timeout):
    """Gather one result per worker, restoring the sampler's order before score recovery."""
    batches = {}
    deadline = time.monotonic() + timeout
    while len(batches) < len(workers):
        for rank, worker in enumerate(workers):
            if worker.exitcode is not None:
                raise RuntimeError(f"Worker {rank} exited early (code {worker.exitcode})")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            missing = sorted(set(range(len(workers))) - set(batches))
            raise TimeoutError(f"Timed out waiting for workers {missing} after {timeout}s")
        try:
            rank, batch = result_queue.get(timeout=min(1.0, remaining))
        except Empty:
            continue
        if rank in batches or not 0 <= rank < len(workers):
            raise RuntimeError(f"Unexpected result from worker {rank}")
        if [r["task"]["task_id"] for r in batch] != [task["task_id"] for task in chunks[rank]]:
            raise RuntimeError(f"Worker {rank} returned unexpected tasks")
        batches[rank] = batch
    return [result for rank in range(len(workers)) for result in batches[rank]]


def check_output_paths(*paths):
    used = set()
    for path in paths:
        if not path:
            continue
        path = os.path.realpath(path)
        if path in used or os.path.exists(path):
            raise FileExistsError(f"Use distinct, new output paths. Refusing to reuse {path}")
        used.add(path)


def run_multi_gpu_loop(args):
    global TARGET_JSON_FILE
    TARGET_JSON_FILE = args.target_json_file
    check_output_paths(args.db_path, args.log_path, args.dump_pairs, args.dump_cot)
    if (args.batch_size is not None and args.batch_size < 1) or not 1 <= args.start_loop <= args.max_loops:
        raise ValueError("Invalid batch size or loop range")
    if not math.isfinite(args.worker_timeout) or args.worker_timeout <= 0:
        raise ValueError("--worker_timeout must be a finite positive number")
    if not math.isfinite(args.tie_threshold) or args.tie_threshold < 0:
        raise ValueError("--tie_threshold must be finite and non-negative")
    sampler_rng = random.Random(args.seed)
    db_data = {}
    all_videos = load_video_pool()
    if len(all_videos) < 2:
        raise ValueError("At least two videos are required for pairwise evaluation")

    sizes = batch_sizes(len(all_videos))
    if not args.batch_size and not args.pair_list and args.max_loops > BATCHES:
        raise ValueError(f'The paper schedule has {BATCHES} batches')
    # Direct invocations have the same defaults as the benchmark launcher.
    os.environ.setdefault('VERSUSQ_PAPER_EVAL', '1')
    if os.environ['VERSUSQ_PAPER_EVAL'] == '1':
        os.environ.update(USE_MOTION_ENCODER='true', FPS_MIN_FRAMES='16', FPS_MAX_FRAMES='16',
                          MOTION_FRAME_SIZE='224', MOTION_MAX_FRAMES='64', MOTION_TOKEN_ID='151669')
        os.environ.setdefault('VIDEO_MAX_PIXELS', '786432')
        os.environ.setdefault('VIDEO_MIN_PIXELS', '147456')

    import torch
    num_gpus = torch.cuda.device_count()
    if not num_gpus:
        raise RuntimeError("No CUDA devices visible. Check CUDA_VISIBLE_DEVICES.")

    generic_text = DEFAULT_GENERIC_COT
    if args.generic_cot_file:
        with open(args.generic_cot_file, 'r', encoding='utf-8') as f:
            generic_text = f.read().strip()
    cot_cfg = {
        'mode': args.cot_mode,
        'cot_source': args.cot_source,
        'generic_text': generic_text,
        'truncate_ratio': args.truncate_ratio,
        'shuffle_seed': args.shuffle_seed,
        'canonicalize': args.canonicalize_cot,
        'key_mode': args.cot_key,
        'dump_debug_fingerprints': args.dump_debug_fingerprints,
    }

    # Replaying a fixed match schedule is what makes comparisons reproducible across CoT conditions:
    # otherwise the adaptive pairing would diverge as soon as predictions differ.
    schedule = load_pair_schedule(args.pair_list) if args.pair_list else None

    print(f"Loaded {len(all_videos)} videos from {args.target_json_file}")
    print(f"TIE_THRESHOLD = {args.tie_threshold}   seed = {args.seed}")
    print(f"Available GPUs: {num_gpus}")
    print(f"Checkpoint: {args.model_path}")
    print(f"Base model: {args.base_model_path}")
    print(f"CoT mode: {args.cot_mode}"
          + (f"   source: {args.cot_source}" if args.cot_source else "")
          + (f"   truncate_ratio: {args.truncate_ratio}" if args.cot_mode == 'truncate' else "")
          + (f"   canonicalize: {args.canonicalize_cot}   key: {args.cot_key}"))
    if schedule is not None:
        print(f"Replaying fixed pair schedule from {args.pair_list}: {len(schedule)} loops")
    if args.dump_pairs:
        print(f"Dumping pair schedule to {args.dump_pairs}")
    if args.dump_cot:
        print(f"Dumping generated rationales to {args.dump_cot}")

    # Setup frame saving directory
    save_frames_dir = getattr(args, 'save_frames_dir', None)
    save_frames_count = getattr(args, 'save_frames_count', 10)
    if save_frames_dir:
        os.makedirs(save_frames_dir, exist_ok=True)
        print(f"Will save sampled frames for first {save_frames_count} pairs per GPU to: {save_frames_dir}")

    ctx = get_context("spawn")
    task_queues = [ctx.Queue(maxsize=1) for _ in range(num_gpus)]
    result_queue = ctx.Queue()

    workers = []
    try:
        for i in range(num_gpus):
            p = ctx.Process(
                target=inference_worker,
                args=(i, task_queues[i], result_queue, args.model_path, args.base_model_path,
                      save_frames_dir, save_frames_count, cot_cfg, args.tie_threshold),
            )
            p.start()
            workers.append(p)

        loop_idx = args.start_loop
        total_wins = total_losses = total_ties = total_errors = 0

        while loop_idx <= args.max_loops:
            loop_start_time = time.time()

            if schedule is not None:
                sched_idx = loop_idx - args.start_loop
                if sched_idx >= len(schedule):
                    print(f"Pair schedule exhausted after {sched_idx} loops.")
                    break
                new_tasks = schedule[sched_idx]
            else:
                size = args.batch_size or sizes[loop_idx - 1]
                new_tasks = sample_new_tasks(db_data, all_videos, size, loop_idx, sampler_rng)
            # Tiny fixtures can have fewer than 50 queries in total.
            if not new_tasks:
                loop_idx += 1
                continue

            if args.dump_pairs:
                dump_pair_schedule(args.dump_pairs, loop_idx, new_tasks)

            chunk_size = (len(new_tasks) + num_gpus - 1) // num_gpus
            chunks = [new_tasks[i * chunk_size:(i + 1) * chunk_size] for i in range(num_gpus)]
            for queue, chunk in zip(task_queues, chunks):
                queue.put(chunk, timeout=args.worker_timeout)
            all_results = collect_results(workers, result_queue, chunks, args.worker_timeout)

            wins = sum(1 for r in all_results if r['score_a'] == 1)
            losses = sum(1 for r in all_results if r['score_a'] == -1)
            ties = sum(1 for r in all_results if r['score_a'] == 0 and r['pred_value'] is not None)
            errors = sum(1 for r in all_results if r['pred_value'] is None)
            total_wins += wins
            total_losses += losses
            total_ties += ties
            total_errors += errors

            if args.dump_cot:
                append_log(args.dump_cot, [
                    {"key": cot_lookup_key(r['task'], args.cot_key),
                     "pair_key": pair_key(r['task']),
                     "task_id": r['task'].get('task_id'),
                     "completion": r['generated_text'],
                     "pred_value": r['pred_value']}
                    for r in all_results if r.get('generated_text')
                ])

            db_data, logs = update_db_with_results(db_data, all_results)
            append_log(args.log_path, logs)
            # The complete comparison history is already persisted in the log.
            save_json(args.db_path, {k: v for k, v in db_data.items() if k != 'comparisons'})

            elapsed = time.time() - loop_start_time
            print(f"[Loop {loop_idx}] {len(all_results)} pairs in {elapsed:.2f}s | "
                  f"V1={wins} V2={losses} Tie={ties} Err={errors} | "
                  f"Cumulative V1={total_wins} V2={total_losses} Tie={total_ties} Err={total_errors}")
            if errors:
                raise RuntimeError(f"{errors} failed comparisons in loop {loop_idx}. See {args.log_path}")
            loop_idx += 1

        if total_wins + total_losses + total_ties == 0:
            raise RuntimeError("No comparisons completed")
        for queue in task_queues:
            queue.put(None, timeout=5)
        for worker in workers:
            worker.join(timeout=30)
            if worker.exitcode != 0:
                raise RuntimeError(f"Worker {worker.pid} failed to shut down cleanly")
    finally:
        # A failed model load or worker crash must not leave peers waiting for tasks.
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
                if worker.is_alive():
                    worker.kill()
                    worker.join(timeout=5)
        for queue in [*task_queues, result_queue]:
            queue.cancel_join_thread()
            queue.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VersusQ adaptive LSQ evaluation")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to checkpoint directory (with regression head)")
    parser.add_argument("--base_model_path", type=str, required=True,
                        help="Path to the base model (e.g., Qwen3-VL-4B-Instruct)")
    parser.add_argument("--db_path", type=str, required=True)
    parser.add_argument("--log_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, help="Override the adaptive schedule for custom experiments")
    parser.add_argument("--mini_batch_size", type=int, default=1)
    parser.add_argument("--max_loops", type=int, default=BATCHES)
    parser.add_argument("--start_loop", type=int, default=1)
    parser.add_argument("--target_json_file", type=str, default=TARGET_JSON_FILE)
    parser.add_argument("--tie_threshold", type=float, default=0.2)
    parser.add_argument("--save_frames_dir", type=str, default=None,
                        help="Directory to save sampled frames for the first N comparison pairs. "
                             "If not set, frames are not saved.")
    parser.add_argument("--save_frames_count", type=int, default=10,
                        help="Number of comparison pairs (per GPU) to save frames for (default: 10)")

    # --- Rationale faithfulness ablation ---
    parser.add_argument("--worker_timeout", type=float, default=14400,
                        help="Maximum seconds per batch, including model loading for batch one")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed for the adaptive pair sampler")
    parser.add_argument("--cot_mode", type=str, default="generated", choices=COT_MODES,
                        help="generated: normal run. All other modes skip generation and read the "
                             "rationale from --cot_source, replacing the <think> body: "
                             "replay (verbatim, sanity control), empty, generic, shuffled "
                             "(rationale of another pair), swapped (Video1/Video2 roles flipped), "
                             "truncate (first --truncate_ratio of the sentences)")
    parser.add_argument("--cot_source", type=str, default=None,
                        help="Rationale jsonl produced by a previous --dump_cot run. "
                             "Required for every --cot_mode except 'generated'")
    parser.add_argument("--dump_cot", type=str, default=None,
                        help="Write generated rationales to this jsonl so later runs can replay them")
    parser.add_argument("--truncate_ratio", type=float, default=0.5,
                        help="Fraction of rationale sentences to keep when --cot_mode truncate")
    parser.add_argument("--generic_cot_file", type=str, default=None,
                        help="Text file with the generic rationale for --cot_mode generic "
                             "(defaults to a built-in template)")
    parser.add_argument("--shuffle_seed", type=int, default=0,
                        help="Seed for the donor assignment used by --cot_mode shuffled")
    parser.add_argument("--canonicalize_cot", action="store_true", default=False,
                        help="Normalize generated/source rationales to "
                             "<think>...</think><answer> before appending the regression "
                             "placeholder. This also supports checkpoints that emit plain "
                             "rationales ending in <|im_end|>.")
    parser.add_argument("--cot_key", type=str, default="pair",
                        choices=("pair", "task_id"),
                        help="Key used to join --cot_source to --pair_list. Use task_id for "
                             "exact replay when the schedule contains duplicate video pairs.")
    parser.add_argument("--dump_debug_fingerprints", action="store_true", default=False,
                        help="Smoke-test aid: add input-token hashes and the final placeholder "
                             "hidden vector to batch_log.jsonl. Do not enable for full runs.")
    parser.add_argument("--pair_list", type=str, default=None,
                        help="Replay the match schedule dumped by --dump_pairs, so scores "
                             "across CoT conditions are driven by identical comparisons")
    parser.add_argument("--dump_pairs", type=str, default=None,
                        help="Write the sampled match schedule to this jsonl")

    args = parser.parse_args()
    if args.cot_mode != 'generated' and not args.cot_source:
        parser.error(f"--cot_mode {args.cot_mode} requires --cot_source")
    run_multi_gpu_loop(args)
