"""Give vLLM workers access to VersusQ's SlowFast motion pathway.

The plugin filters HF-specific checkpoint keys and injects the projected motion
features used by the HF trainer. Incomplete motion inputs stop the rollout.

vLLM workers are separate processes that only receive token ids, so the features are
routed through the ids themselves: the template tags each motion block with the
video's index in the shared manifest (see slowfast_motion.encode_motion_tokens). Here
we decode that tag, load the matching SlowFast features, project them with a copy of
the trained motion MLP and splice them into the input embeddings.

Registered through the ``vllm.general_plugins`` entry point, which vLLM loads once per
process -- including every worker.

Environment variables:
    VERSUSQ_VLLM_PLUGIN    set to 1 to enable VersusQ rollouts (off by default)
    MOTION_MANIFEST        path to the shared manifest JSON
    MOTION_MLP_STATE       path to the pointer file naming the current motion MLP state
    MOTION_TOKEN_ID        motion placeholder token id (default 151669)
    MOTION_CACHE_MAX_SIZE  number of feature tensors to keep in memory (default 10000)
"""

import json
import logging
import os
import re
import uuid
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

_state = {
    'mlp': None,
    'mlp_key': None,
    'features': {},
}


def publish_motion_mlp(pointer, state, version):
    """Publish an immutable projector and retain its predecessor across restarts.

    One trainer (rank zero) writes each pointer. Global steps can repeat or decrease
    when resuming, so step numbers alone are not a publication id or a deletion order.
    """
    pointer = Path(pointer).absolute()
    directory = pointer.with_name(pointer.name + '.states')
    directory.mkdir(parents=True, exist_ok=True)
    previous = json.loads(pointer.read_text()) if pointer.exists() else {}
    publication = uuid.uuid4().hex
    target = directory / f'{int(version)}.{publication}.pt'
    tmp = pointer.with_name(f'.{pointer.name}.{publication}.tmp')
    try:
        torch.save(state, target)
        tmp.write_text(json.dumps({'version': int(version), 'path': str(target),
                                   'previous_path': previous.get('path')}))
        os.replace(tmp, pointer)
    except Exception:
        tmp.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        raise

    # Only remove an older export owned by this pointer. Never sort by step or
    # sweep unrelated files in the run directory.
    stale = Path(previous.get('previous_path') or '.')
    if (stale.parent == directory and re.fullmatch(r'\d+\.[0-9a-f]{32}\.pt', stale.name)
            and str(stale) != previous.get('path') and stale != target):
        try:
            stale.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning('[versusq-motion] unable to remove %s: %s', stale, exc)
    return str(target)


def _manifest():
    path = os.environ.get('MOTION_MANIFEST', '')
    if not os.path.isfile(path):
        raise RuntimeError(f'[versusq-motion] MOTION_MANIFEST is missing: {path!r}')
    from swift.llm.model.model.slowfast_motion import MotionManifest
    manifest = MotionManifest.load(path)  # cached by path in the worker process
    if not manifest or not manifest.entries:
        raise RuntimeError('[versusq-motion] MOTION_MANIFEST is missing or empty')
    return manifest


def _projector_pointer():
    pointer = os.environ.get('MOTION_MLP_STATE', '')
    if not os.path.isfile(pointer):
        raise RuntimeError(f'[versusq-motion] MOTION_MLP_STATE is missing: {pointer!r}')
    with open(pointer) as f:
        info = json.load(f)
    version, path = info.get('version'), info.get('path')
    if not path or not os.path.isfile(path):
        raise RuntimeError(f'[versusq-motion] projector file is missing: {path!r}')
    return version, path


def _load_motion_mlp(device, dtype):
    """Load the projector exported by the trainer after each weight sync."""
    version, path = _projector_pointer()
    key = (version, path, device, dtype)
    if _state['mlp'] is not None and key == _state['mlp_key']:
        return _state['mlp']

    from swift.llm.model.model.slowfast_motion import create_motion_mlp_from_state_dict
    sd = torch.load(path, map_location='cpu', weights_only=True)
    mlp = create_motion_mlp_from_state_dict(sd)
    mlp = mlp.to(device=device, dtype=dtype).eval()
    for p in mlp.parameters():
        p.requires_grad = False
    _state['mlp'] = mlp
    _state['mlp_key'] = key
    logger.info('[versusq-motion] loaded motion MLP version %s from %s', version, path)
    return mlp


def _features_for(index, manifest):
    cache = _state['features']
    path = manifest.feature_path(index)
    if not os.path.isfile(path):
        raise RuntimeError(f'[versusq-motion] missing feature file {path} for index {index}')
    if path in cache:
        return cache[path]
    data = torch.load(path, map_location='cpu', weights_only=True)
    feat = data['features']
    count = manifest.num_frames(index)
    if (count <= 3 or data['num_frames'] != count or tuple(feat.shape) != (count, 256)
            or not feat.is_floating_point() or not torch.isfinite(feat).all()
            or data.get('video_path', manifest.entries[index]['path']) != manifest.entries[index]['path']):
        raise ValueError(f'[versusq-motion] invalid feature data for index {index} in {path}')
    limit = int(os.environ.get('MOTION_CACHE_MAX_SIZE', '10000'))
    if limit > 0:
        if len(cache) >= limit:
            cache.pop(next(iter(cache)))
        cache[path] = feat
    return feat


def _motion_blocks(input_ids, motion_token_id):
    """Split the flat token stream into contiguous motion placeholder runs."""
    from swift.llm.model.model.slowfast_motion import motion_token_mask

    mask = motion_token_mask(input_ids, motion_token_id)
    if not bool(mask.any()):
        return [], mask

    positions = torch.nonzero(mask.flatten(), as_tuple=False).flatten().tolist()
    blocks, start, prev = [], positions[0], positions[0]
    for pos in positions[1:]:
        if pos != prev + 1:
            blocks.append((start, prev))
            start = pos
        prev = pos
    blocks.append((start, prev))
    return blocks, mask


def _inject(model, input_ids, inputs_embeds):
    motion_token_id = int(os.environ.get('MOTION_TOKEN_ID', '151669'))
    flat_ids = input_ids.flatten()
    blocks, _ = _motion_blocks(flat_ids, motion_token_id)
    if not blocks:
        # Text-only decode steps have no motion positions.
        return inputs_embeds

    manifest = _manifest()
    mlp = _load_motion_mlp(inputs_embeds.device, inputs_embeds.dtype)

    from swift.llm.model.model.slowfast_motion import MOTION_IDX_DIGITS, decode_motion_index

    flat_embeds = inputs_embeds.view(-1, inputs_embeds.shape[-1])
    for start, end in blocks:
        count = end - start + 1
        index = decode_motion_index(flat_ids[start:start + MOTION_IDX_DIGITS].tolist(), motion_token_id)
        if index is None or index >= len(manifest.entries):
            # A chunked prefill can split a block so the digits land in an earlier chunk.
            raise RuntimeError(f'[versusq-motion] unresolved motion block at {start}..{end} (length {count}). '
                               'Check manifest indices and chunked prefill settings.')
        feat = _features_for(index, manifest)
        if feat.shape[0] != count:
            raise RuntimeError(f'[versusq-motion] index {index} has {feat.shape[0]} frames '
                               f'but the prompt reserved {count} slots')
        with torch.no_grad():
            embeds = mlp(feat.to(inputs_embeds.device, inputs_embeds.dtype))
        flat_embeds[start:end + 1] = embeds
    return inputs_embeds


# VersusQ checkpoints carry modules that only exist on the HF side. vLLM's loader raises
# on unknown parameter names, so they are dropped here; the projector comes back in through
# MOTION_MLP_STATE and the frozen SlowFast trunk is never needed in the worker.
_EXTRA_MODULE_PREFIXES = ('_margin_regression_head.', 'slowfast_model.', 'motion_mlp.')


def _patch_load_weights(cls):
    original = cls.load_weights

    def load_weights(self, weights):
        dropped = []

        def keep(items):
            for name, tensor in items:
                if name.startswith(_EXTRA_MODULE_PREFIXES):
                    dropped.append(name)
                    continue
                yield name, tensor

        loaded = original(self, keep(weights))
        if dropped:
            logger.info('[versusq-motion] skipped %d HF-only weights (e.g. %s)',
                        len(dropped), dropped[0])
        return loaded

    cls.load_weights = load_weights


def _patch_vit_attn_backend():
    """Optionally override vLLM's choice of vision attention backend.

    On an sm_80 card vLLM picks FLASH_ATTN for the ViT after only checking head size
    and dtype, but the bundled _vllm_fa2_C kernels ship PTX that a CUDA 12.2 driver
    cannot JIT ("the provided PTX was compiled with an unsupported toolchain"), so the
    engine dies while warming up the vision encoder. TORCH_SDPA is plain PyTorch and
    runs anywhere. Set VERSUSQ_VIT_ATTN_BACKEND to override.
    """
    name = os.environ.get('VERSUSQ_VIT_ATTN_BACKEND', 'DEFAULT')
    if name.upper() == 'DEFAULT':
        return

    from vllm.platforms import current_platform
    from vllm.platforms.interface import _Backend

    backend = getattr(_Backend, name.upper(), None)
    if backend is None:
        logger.warning('[versusq-motion] unknown ViT attention backend %r; leaving default', name)
        return

    cls = type(current_platform)
    cls.get_vit_attn_backend = classmethod(lambda cls, head_size, dtype: backend)
    logger.info('[versusq-motion] forced ViT attention backend to %s', backend)


def register():
    """Teach vLLM workers about VersusQ's extra modules and the motion pathway."""
    # vLLM discovers every installed general plugin, even for unrelated models.
    if os.environ.get('VERSUSQ_VLLM_PLUGIN') != '1':
        return
    # Check prerequisites before touching any model class or platform backend.
    _manifest()
    _projector_pointer()
    from vllm.model_executor.models.qwen3_vl import Qwen3VLForConditionalGeneration

    if getattr(Qwen3VLForConditionalGeneration, '_versusq_motion_patched', False):
        return
    original = Qwen3VLForConditionalGeneration.get_input_embeddings
    _patch_vit_attn_backend()
    _patch_load_weights(Qwen3VLForConditionalGeneration)

    def get_input_embeddings(self, input_ids, multimodal_embeddings=None, **kwargs):
        inputs_embeds = original(self, input_ids, multimodal_embeddings, **kwargs)
        return _inject(self, input_ids, inputs_embeds)

    Qwen3VLForConditionalGeneration.get_input_embeddings = get_input_embeddings
    Qwen3VLForConditionalGeneration._versusq_motion_patched = True
    logger.info('[versusq-motion] patched Qwen3VLForConditionalGeneration.get_input_embeddings')
