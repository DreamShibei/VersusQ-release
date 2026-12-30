# Modified for VersusQ. See ms-swift/MODIFICATIONS.md.
# --------------------------------------------------------
# SlowFast Motion Encoder for Qwen3-VL
# Adapted from VQA² (Visual Question Answering for Video Quality Assessment)
#
# Key design (VQA² style):
#   - Only use fast pathway features (256-dim per frame)
#   - AdaptiveAvgPool2d squashes spatial dims only, preserving temporal dim
#   - Produces T tokens per video (one per frame), NOT 1 global token
#   - MLP projects 256 -> llm_hidden_size
# --------------------------------------------------------

import hashlib
import json
import os
import threading

import torch
import torch.nn as nn

# SlowFast fast pathway output dim
SLOWFAST_FEATURE_DIM = 256

# Motion placeholder tokens occupy unused ids at the tail of the Qwen3-VL vocabulary
# (added_tokens end at 151668, vocab_size is 151936). The first MOTION_IDX_DIGITS
# placeholders of each video encode that video's index in the motion manifest, base
# MOTION_IDX_RADIX, as ids MOTION_IDX_BASE + digit. Keeping the index inside input_ids
# is what lets a vLLM worker process recover the features on its own: the worker only
# ever receives token ids, never the template's side channels.
MOTION_IDX_RADIX = 256
MOTION_IDX_DIGITS = 3


def motion_idx_base(motion_token_id: int) -> int:
    """Return the first token id of the index-digit range for a motion token id."""
    return int(os.environ.get('MOTION_IDX_BASE', motion_token_id + 1))


def motion_token_mask(input_ids: torch.Tensor, motion_token_id: int) -> torch.Tensor:
    """Boolean mask selecting every motion placeholder position, digits included."""
    base = motion_idx_base(motion_token_id)
    return (input_ids == motion_token_id) | ((input_ids >= base) & (input_ids < base + MOTION_IDX_RADIX))


def encode_motion_tokens(index: int, count: int, motion_token_id: int):
    """Build the placeholder token ids for one video's motion block.

    The leading MOTION_IDX_DIGITS ids spell out ``index``; the rest are plain motion
    tokens. All of them are overwritten with motion embeddings before the LLM sees
    them, so the digits only ever act as a routing tag.
    """
    if count <= 0:
        return []
    if index is None or count <= MOTION_IDX_DIGITS:
        return [motion_token_id] * count
    base = motion_idx_base(motion_token_id)
    digits = []
    remaining = int(index)
    for _ in range(MOTION_IDX_DIGITS):
        digits.append(base + remaining % MOTION_IDX_RADIX)
        remaining //= MOTION_IDX_RADIX
    if remaining:
        raise ValueError(f'motion manifest index {index} exceeds '
                         f'{MOTION_IDX_RADIX ** MOTION_IDX_DIGITS} entries')
    return digits + [motion_token_id] * (count - MOTION_IDX_DIGITS)


def decode_motion_index(token_ids, motion_token_id: int):
    """Inverse of :func:`encode_motion_tokens`; returns None if the digits are absent."""
    base = motion_idx_base(motion_token_id)
    if len(token_ids) < MOTION_IDX_DIGITS:
        return None
    index = 0
    for pos in range(MOTION_IDX_DIGITS - 1, -1, -1):
        digit = int(token_ids[pos]) - base
        if not 0 <= digit < MOTION_IDX_RADIX:
            return None
        index = index * MOTION_IDX_RADIX + digit
    return index


def video_path_to_hash(video_path: str) -> str:
    """Same keying as eval/precompute_slowfast_features.py."""
    return hashlib.md5(video_path.encode('utf-8')).hexdigest()


class MotionManifest:
    """Maps video paths to a stable integer index and back to a feature file.

    Built by tools/build_motion_manifest.py and shared, read-only, by the trainer and
    every vLLM worker. Lookups are cached per process.
    """

    _cache = {}
    _lock = threading.Lock()

    def __init__(self, path: str):
        with open(path) as f:
            data = json.load(f)
        self.feature_dir = data['feature_dir']
        self.entries = data['entries']  # index -> {hash, num_frames}
        self.path_to_index = {e['path']: i for i, e in enumerate(self.entries)}

    @classmethod
    def load(cls, path: str = ''):
        path = path or os.environ.get('MOTION_MANIFEST', '')
        if not path or not os.path.exists(path):
            return None
        with cls._lock:
            if path not in cls._cache:
                cls._cache[path] = cls(path)
            return cls._cache[path]

    def index_of(self, video_path):
        if not isinstance(video_path, str):
            return None
        return self.path_to_index.get(video_path)

    def feature_path(self, index: int):
        entry = self.entries[index]
        return os.path.join(entry.get('feature_dir', self.feature_dir), f"{entry['hash']}.pt")

    def num_frames(self, index: int) -> int:
        return int(self.entries[index]['num_frames'])


def load_motion_state(model_dir, prefix):
    """Read one custom module, without materializing unrelated checkpoint tensors."""
    if not model_dir or not os.path.isdir(model_dir):
        return {}
    index_path = os.path.join(model_dir, 'model.safetensors.index.json')
    if os.path.isfile(index_path):
        with open(index_path) as f:
            weights = json.load(f)['weight_map']
        shards = sorted({name for key, name in weights.items() if key.startswith(prefix)})
    elif os.path.isfile(os.path.join(model_dir, 'model.safetensors')):
        shards = ['model.safetensors']
    elif os.path.isfile(os.path.join(model_dir, 'pytorch_model.bin')):
        state = torch.load(os.path.join(model_dir, 'pytorch_model.bin'), weights_only=True, map_location='cpu')
        return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    else:
        return {}

    from safetensors import safe_open
    state = {}
    for shard in shards:
        with safe_open(os.path.join(model_dir, shard), framework='pt', device='cpu') as f:
            for key in f.keys():
                if key.startswith(prefix):
                    state[key[len(prefix):]] = f.get_tensor(key)
    return state


def pack_pathway_output(frames, device):
    """
    Prepare output as a list of tensors for SlowFast model.
    Each tensor corresponds to a unique pathway.

    Args:
        frames (tensor): frames of images sampled from the video.
            Shape: [T, C, H, W] (single video, no batch dim)

    Returns:
        frame_list (list): [slow_pathway, fast_pathway]
            slow_pathway: [1, C, T//4, H, W]
            fast_pathway: [1, C, T, H, W]
    """
    # Add batch dim and transpose to [1, C, T, H, W]
    x = frames.unsqueeze(0).permute(0, 2, 1, 3, 4)  # [1, C, T, H, W]
    T = x.shape[2]

    # Slow pathway: 1/4 frame rate (same as VQA²)
    slow_T = max(1, round(T / 4))
    slow_pathway = x[:, :, :slow_T]

    # Fast pathway: full frame rate
    fast_pathway = x

    return [slow_pathway.to(device), fast_pathway.to(device)]


class SlowFastEncoder(nn.Module):
    """SlowFast R50 feature extractor for motion encoding (VQA² style).

    Output: [T_fast, 256] per video — one 256-dim vector per temporal step.
    Only the fast pathway features are used; spatial dims are pooled away.
    """

    def __init__(self, pretrained=True):
        super().__init__()
        from pytorchvideo.models.hub import slowfast_r50

        slowfast_pretrained_features = nn.Sequential(
            *list(slowfast_r50(pretrained=pretrained).children())[0]
        )

        self.feature_extraction = nn.Sequential()
        self.fast_avg_pool = nn.Sequential()

        # Use first 5 stages of SlowFast R50
        for x in range(0, 5):
            self.feature_extraction.add_module(
                str(x), slowfast_pretrained_features[x]
            )

        # AdaptiveAvgPool2d: squash spatial dims (H,W) to 1x1, keep temporal dim T
        self.fast_avg_pool.add_module(
            'fast_avg_pool', nn.AdaptiveAvgPool2d(output_size=1)
        )

        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # Recursive model.train() must not update the frozen trunk's BatchNorm buffers.
        return super().train(False)

    def forward(self, x):
        """
        Args:
            x: list of [slow_pathway, fast_pathway]
                slow_pathway: [1, C, T_slow, H, W]
                fast_pathway: [1, C, T_fast, H, W]

        Returns:
            embeddings: [T_fast, 256] — per-frame motion features
        """
        with torch.no_grad():
            x1 = self.feature_extraction(x)

            # Only use fast pathway output
            # x1[1] shape: [1, 256, T_fast, H', W'] (after feature extraction)
            fast_feature = x1[1]

            # Pool spatial dims: [1, 256, T_fast, H', W'] -> [1, 256, T_fast, 1, 1]
            # AdaptiveAvgPool2d operates on last 2 dims
            # Need to reshape: [1, 256, T_fast, H', W'] -> [1*T_fast, 256, H', W']
            B, C, T, H, W = fast_feature.shape
            fast_feature = fast_feature.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
            fast_feature = self.fast_avg_pool(fast_feature)  # [B*T, 256, 1, 1]
            fast_feature = fast_feature.squeeze(-1).squeeze(-1)  # [B*T, 256]
            fast_feature = fast_feature.reshape(B, T, C)  # [1, T, 256]
            fast_feature = fast_feature.squeeze(0)  # [T, 256]

        return fast_feature


def create_motion_mlp(llm_hidden_size: int, init_small: bool = True, use_layernorm: bool = None):
    """
    Create a motion MLP that projects SlowFast fast-pathway features to LLM hidden space.
    VQA² style: 256 -> llm_hidden_size (2-layer MLP with GELU).

    When ``use_layernorm`` (or env ``MOTION_MLP_LAYERNORM=true``) is enabled, prepends
    ``nn.LayerNorm(256)`` and uses zero-mean small normal initialization so initial motion
    embeddings match the L2 norm of Qwen3-VL token embeddings (~0.3) instead of producing
    ~80-norm all-positive spikes from ``uniform_(0, 1e-2)`` on ReLU SlowFast features.
    """
    if use_layernorm is None:
        use_layernorm = os.environ.get('MOTION_MLP_LAYERNORM', 'false').strip().lower() in ('true', '1', 'yes')

    if use_layernorm:
        mlp = nn.Sequential(
            nn.LayerNorm(SLOWFAST_FEATURE_DIM),
            nn.Linear(SLOWFAST_FEATURE_DIM, llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size),
        )
        if init_small:
            nn.init.normal_(mlp[1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(mlp[1].bias)
            nn.init.normal_(mlp[3].weight, mean=0.0, std=5e-4)
            nn.init.zeros_(mlp[3].bias)
        return mlp

    mlp = nn.Sequential(
        nn.Linear(SLOWFAST_FEATURE_DIM, llm_hidden_size),
        nn.GELU(),
        nn.Linear(llm_hidden_size, llm_hidden_size),
    )

    if init_small:
        for m in mlp.modules():
            if isinstance(m, nn.Linear):
                m.weight.data.uniform_(0.0, 1e-2)
                m.bias.data.zero_()

    return mlp


def create_motion_mlp_from_state_dict(state_dict: dict):
    """Rebuild and load a motion MLP matching either the LayerNorm or legacy layout."""
    if '3.weight' in state_dict:
        hidden = state_dict['3.weight'].shape[0]
        mlp = create_motion_mlp(hidden, init_small=False, use_layernorm=True)
    else:
        hidden = state_dict['2.weight'].shape[0]
        mlp = create_motion_mlp(hidden, init_small=False, use_layernorm=False)
    mlp.load_state_dict(state_dict, strict=True)
    return mlp
