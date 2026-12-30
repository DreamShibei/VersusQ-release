# Copyright (c) Alibaba, Inc. and its affiliates.
# Modified for VersusQ. See ms-swift/MODIFICATIONS.md.
import warnings
from typing import Dict, List, Optional, Tuple, Union, Literal

import torch
import torch.nn as nn
from accelerate.utils import gather_object
from peft import PeftModel
from transformers import PreTrainedModel
from transformers.utils.versions import require_version
from trl import DPOTrainer as HFDPOTrainer
from trl.trainer.dpo_config import DPOConfig
from trl.trainer.utils import RunningMoments

from swift.llm import to_device
from swift.utils import get_logger
from ..mixin import DataLoaderMixin, SwiftMixin
from .rlhf_mixin import RLHFTrainerMixin

import torch.nn.functional as F
from transformers import PreTrainedModel


del HFDPOTrainer.__init__
logger = get_logger()


def new_gather_function(tensor):
    tensor_list = gather_object([tensor])
    tensor_list = [t[None] if t.ndim == 0 else t for t in tensor_list]
    return torch.concat(to_device(tensor_list, tensor.device), dim=0)


class DPOTrainer(RLHFTrainerMixin, SwiftMixin, DataLoaderMixin, HFDPOTrainer):

    def __init__(self,
                 model: Optional[Union[PreTrainedModel, nn.Module, str]] = None,
                 ref_model: Optional[Union[PreTrainedModel, nn.Module, str]] = None,
                 *_args,
                 **kwargs):
        from trl.trainer import FDivergenceConstants
        args = kwargs['args']
        self.label_smoothing = args.label_smoothing
        if 'loss_weights' in DPOConfig.__dict__:
            # trl >= 0.20
            self.loss_type = args.loss_type if isinstance(args.loss_type, list) else [args.loss_type]
            self.loss_weights = args.loss_weights
        else:
            self.loss_type = args.loss_type

        loss_types = self.loss_type if isinstance(self.loss_type, list) else [self.loss_type]
        for loss_type in loss_types:
            if (loss_type in ['hinge', 'ipo', 'bco_pair', 'sppo_hard', 'nca_pair', 'apo_zero', 'apo_down']
                    and args.label_smoothing > 0):
                warnings.warn(
                    f'You are using the {loss_type} loss type that does not support label smoothing. The '
                    '`label_smoothing` parameter will be ignored. '
                    'Set `label_smoothing` to `0.0` to remove this warning.',
                    UserWarning,
                )
            if loss_type == 'kto_pair':
                raise ValueError('Support for kto_pair has been removed in DPOTrainer. Please use KTOTrainer.')

        self.precompute_ref_log_probs = args.precompute_ref_log_probs
        self.f_divergence_type = args.f_divergence_type
        self.f_divergence_params = {FDivergenceConstants.ALPHA_DIVERGENCE_COEF_KEY: args.f_alpha_divergence_coef}
        self.is_peft_model = isinstance(model, PeftModel)

        self.ref_adapter_name = args.ref_adapter_name
        self.model_adapter_name = None
        self.reference_free = args.reference_free
        self.use_weighting = False
        # Rank-diff / margin scale for ladder-sampled pairs: loss uses margin in -log sigmoid(... - margin_scale * margin).
        self.dpo_margin_scale = getattr(args, 'dpo_margin_scale', None)
        self.answer_only_loss = getattr(args, 'answer_only_loss', False)

        super().__init__(model, ref_model, *_args, **kwargs)

        if self.answer_only_loss:
            tokenizer = self.processing_class
            self._answer_start_ids = tokenizer.encode('<answer>', add_special_tokens=False)
            self._answer_end_ids = tokenizer.encode('</answer>', add_special_tokens=False)
            logger.info(f'Answer-only DPO loss enabled. '
                        f'<answer> token ids: {self._answer_start_ids}, '
                        f'</answer> token ids: {self._answer_end_ids}')

        if 'bco_pair' in loss_types:
            self.running = RunningMoments(self.accelerator)
        if self.args.ld_alpha is not None:
            require_version('trl>=0.18', '`ld_alpha` requires that "trl>=0.18".')
        if self.template.packing:
            self.accelerator.gather_for_metrics = new_gather_function

    @staticmethod
    def _find_subseq(seq, subseq, start=0):
        """Find the first occurrence of subseq in seq starting from position start."""
        n, m = len(seq), len(subseq)
        for i in range(start, n - m + 1):
            if seq[i:i + m] == subseq:
                return i
        return -1

    def _build_answer_only_mask(self, labels):
        """Build a float mask that is 1.0 only for tokens inside <answer>...</answer> tags.

        If no <answer> tag is found in a row, falls back to all-ones (full response).
        """
        mask = torch.zeros(labels.shape, dtype=torch.float, device=labels.device)
        for i in range(labels.shape[0]):
            row = labels[i].tolist()
            start_pos = self._find_subseq(row, self._answer_start_ids)
            if start_pos == -1:
                mask[i] = 1.0
                continue
            content_start = start_pos + len(self._answer_start_ids)
            end_pos = self._find_subseq(row, self._answer_end_ids, start=content_start)
            if end_pos == -1:
                mask[i, content_start:] = 1.0
            else:
                mask[i, content_start:end_pos] = 1.0
        return mask

    def concatenated_forward(
        self,
        model: nn.Module,
        batch: Dict[str, Union[List, torch.LongTensor]],
        is_ref_model: bool = False
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        batch = batch.copy()

        use_logits_to_keep = self.get_use_logits_to_keep(self.template.sequence_parallel_size == 1)
        if use_logits_to_keep:
            self.prepare_logits_to_keep(batch)
        if self.aux_loss_enabled:
            batch['output_router_logits'] = True
        labels = batch.pop('labels', None)
        if self.is_encoder_decoder:
            batch['labels'] = labels
        text_position_ids = batch.pop('text_position_ids', None)
        if text_position_ids is None:
            text_position_ids = batch.get('position_ids')
        outputs = model(**batch, use_cache=False)
        all_logits = outputs.logits

        if all_logits.shape[1] != labels.shape[1]:
            # for llava, the model returns logits for the entire sequence, including the image tokens
            # (placed before the text tokens)
            all_logits = all_logits[:, -labels.shape[1]:]

        if not self.is_encoder_decoder and self.template.sequence_parallel_size == 1:
            # Shift so that tokens < n predict n
            labels = torch.roll(labels, shifts=-1, dims=1)
        per_token_logps, mean_all_logits, loss_mask = self.get_per_token_logps(
            all_logits, labels, label_pad_token_id=self.label_pad_token_id)
        origin_per_token_logps = per_token_logps

        if self.answer_only_loss:
            answer_mask = self._build_answer_only_mask(labels)
            per_token_logps = per_token_logps * answer_mask

        loss_types = self.loss_type if isinstance(self.loss_type, list) else [self.loss_type]
        if 'ipo' in loss_types:
            size_completion = loss_mask.sum(dim=-1)
            per_token_logps = per_token_logps / size_completion

        output = {}
        if self.template.padding_free:
            cu_seqlens = self.get_cu_seqlens(text_position_ids, batch.get('logits_to_keep'))
            num_examples = (cu_seqlens.shape[0] - 1) // 2
            all_logps = per_token_logps.new_zeros((num_examples * 2, ))
            completion_lengths = (cu_seqlens[1:] - cu_seqlens[:-1])
            chosen_lengths = completion_lengths[:num_examples]
            rejected_lengths = completion_lengths[num_examples:]
            public_lengths = torch.min(chosen_lengths, rejected_lengths)  # l_p in the paper

            for i in range(cu_seqlens.shape[0] - 1):
                start, end = cu_seqlens[i], cu_seqlens[i + 1]
                length = end - start
                public_length = public_lengths[i % num_examples]
                if self.args.ld_alpha is not None and not is_ref_model and length > public_length:
                    front_logps = per_token_logps[:, start:start + public_length].sum()
                    rear_logps = per_token_logps[:, start + public_length:end].sum()
                    all_logps[i] = front_logps + self.args.ld_alpha * rear_logps
                else:
                    all_logps[i] = per_token_logps[:, start:end].sum()
            num_tokens = cu_seqlens[num_examples]
            if not is_ref_model:
                output['nll_loss'] = -origin_per_token_logps[:, :num_tokens][loss_mask[:, :num_tokens]].mean()
            output['chosen_logps'] = all_logps[:num_examples]
            output['rejected_logps'] = all_logps[num_examples:]
            output['mean_chosen_logits'] = mean_all_logits[:, :num_tokens][loss_mask[:, :num_tokens]].mean()
            output['mean_rejected_logits'] = mean_all_logits[:, num_tokens:][loss_mask[:, num_tokens:]].mean()
        else:
            num_examples = labels.shape[0] // 2
            if not is_ref_model:
                output['nll_loss'] = -origin_per_token_logps[:num_examples][loss_mask[:num_examples]].mean()
            if self.args.ld_alpha is not None and not is_ref_model:
                completion_lengths = loss_mask.sum(dim=1)

                chosen_lengths = completion_lengths[:num_examples]
                rejected_lengths = completion_lengths[num_examples:]
                public_lengths = torch.min(chosen_lengths, rejected_lengths)  # l_p in the paper
                public_lengths = torch.cat([public_lengths, public_lengths], dim=0)

                # Use loss_mask to compute position within completion
                # cumsum gives position within completion (1-indexed), subtract 1 to get 0-indexed
                completion_position_ids = (loss_mask.cumsum(dim=1) - 1) * loss_mask

                ld_mask = completion_position_ids < public_lengths.unsqueeze(1)
                # front_mask: positions within public_lengths (shared prefix)
                # rear_mask: positions beyond public_lengths (length-dependent suffix)
                front_mask = (ld_mask & loss_mask).float()
                rear_mask = (~ld_mask & loss_mask).float()
                front_logps = (per_token_logps * front_mask).sum(dim=1)
                rear_logps = (per_token_logps * rear_mask).sum(dim=1)

                all_logps = front_logps + self.args.ld_alpha * rear_logps
            else:
                all_logps = per_token_logps.sum(-1)
            output['chosen_logps'] = all_logps[:num_examples]
            output['rejected_logps'] = all_logps[num_examples:]
            output['mean_chosen_logits'] = mean_all_logits[:num_examples][loss_mask[:num_examples]].mean()
            output['mean_rejected_logits'] = mean_all_logits[num_examples:][loss_mask[num_examples:]].mean()
        if self.aux_loss_enabled:
            output['aux_loss'] = outputs.aux_loss
        return output

    def training_step(self, model, inputs, *args, **kwargs):
        with self.template.forward_context(self.model, inputs):
            return super().training_step(model, inputs, *args, **kwargs)

    def prediction_step(self, model, inputs, *args, **kwargs):
        with self.template.forward_context(self.model, inputs):
            inputs = self._prepare_inputs(inputs)
            return super().prediction_step(model, inputs, *args, **kwargs)

    def get_batch_loss_metrics(
        self,
        model: Union[PreTrainedModel, nn.Module],
        batch: Dict[str, Union[List, torch.LongTensor]],
        train_eval: Literal["train", "eval"] = "train",
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute the DPO loss with Adaptive DA-DPO (Dynamic scaling of KL temperature)."""
        metrics = {}

        if getattr(self.args, "use_liger_loss", False):
            model_output = self._compute_loss_liger(model, batch)
            losses = model_output["loss"]
            chosen_rewards = model_output["chosen_rewards"]
            rejected_rewards = model_output["rejected_rewards"]
        else:
            model_output = self.concatenated_forward(model, batch)

            if "ref_chosen_logps" in batch and "ref_rejected_logps" in batch:
                ref_chosen_logps = batch["ref_chosen_logps"]
                ref_rejected_logps = batch["ref_rejected_logps"]
            else:
                ref_chosen_logps, ref_rejected_logps = self.compute_ref_log_probs(batch)

            losses = 0
            chosen_rewards = 0
            rejected_rewards = 0
            
            # Variables for monitoring the dynamic beta
            batch_beta_hat = None

            for idx, loss_type in enumerate(self.loss_type):
                # ====================================================================
                # Adaptive DA-DPO (margin-based dynamic scaling of the KL temperature)
                # ====================================================================
                if self.dpo_margin_scale is not None and loss_type == "sigmoid" and "margin" in batch:
                    pi_logratios = model_output["chosen_logps"] - model_output["rejected_logps"]
                    ref_logratios = ref_chosen_logps - ref_rejected_logps
                    logits = pi_logratios - ref_logratios

                    raw_margins = batch["margin"].to(logits.device).float()
                    raw_margins = torch.clamp(raw_margins, min=0.0)
                    
                    # 1. Dynamic amplification factor: the larger the margin, the larger the factor
                    # amplify_rate controls how aggressive the amplification is; 0.5 to 1.0 works well
                    # amplify_rate = getattr(self.args, "dpo_amplify_rate", 1.0)
                    # dynamic_multiplier = 1.0 + amplify_rate * raw_margins

                    amplify_rate = getattr(self.args, "dpo_amplify_rate", 1.0)
                    # Lower the starting point to 0.5 (or a smaller value if preferred)
                    dynamic_multiplier = 0.5 + amplify_rate * raw_margins
                    
                    # Safety clamp to keep noisy data from blowing up beta
                    dynamic_multiplier = torch.clamp(dynamic_multiplier, max=5.0)

                    # 2. Compute the dynamic beta_hat
                    beta_hat = self.beta * dynamic_multiplier

                    # 3. Plug into the DA-DPO formula
                    _losses = -F.logsigmoid(beta_hat * logits)

                    # --- Reward metric monitoring ---
                    _chosen_rewards = self.beta * (model_output["chosen_logps"] - ref_chosen_logps).detach()
                    _rejected_rewards = self.beta * (model_output["rejected_logps"] - ref_rejected_logps).detach()
                    
                    batch_beta_hat = beta_hat.detach()
                else:
                    # Fall back to vanilla DPO
                    _losses, _chosen_rewards, _rejected_rewards = self.dpo_loss(
                        model_output["chosen_logps"],
                        model_output["rejected_logps"],
                        ref_chosen_logps,
                        ref_rejected_logps,
                        loss_type,
                        model_output,
                    )

                weight = self.loss_weights[idx] if self.loss_weights else 1.0
                losses = losses + _losses * weight
                chosen_rewards = chosen_rewards + _chosen_rewards * weight
                rejected_rewards = rejected_rewards + _rejected_rewards * weight

        reward_accuracies = (chosen_rewards > rejected_rewards).float()

        if getattr(self.args, "rpo_alpha", None) is not None:
            losses = losses + self.args.rpo_alpha * model_output["nll_loss"]

        if getattr(self, "use_weighting", False) and "policy_weights" in model_output:
            losses = losses * model_output["policy_weights"]

        if getattr(self, "aux_loss_enabled", False) and "aux_loss" in model_output:
            losses = losses + getattr(self, "aux_loss_coef", 0.0) * model_output["aux_loss"]

        # Metric collection
        prefix = "eval_" if train_eval == "eval" else ""
        metrics[f"{prefix}rewards/chosen"] = self.accelerator.gather_for_metrics(chosen_rewards).mean().item()
        metrics[f"{prefix}rewards/rejected"] = self.accelerator.gather_for_metrics(rejected_rewards).mean().item()
        metrics[f"{prefix}rewards/accuracies"] = self.accelerator.gather_for_metrics(reward_accuracies).mean().item()
        metrics[f"{prefix}rewards/margins"] = (
            self.accelerator.gather_for_metrics(chosen_rewards - rejected_rewards).mean().item()
        )
        
        # Dynamic beta monitoring
        if batch_beta_hat is not None:
            metrics[f"{prefix}dpo/beta_hat_mean"] = self.accelerator.gather_for_metrics(batch_beta_hat).mean().item()
            metrics[f"{prefix}dpo/beta_hat_max"] = self.accelerator.gather_for_metrics(batch_beta_hat).max().item()
            metrics[f"{prefix}dpo/beta_hat_min"] = self.accelerator.gather_for_metrics(batch_beta_hat).min().item()
            
        if getattr(self.args, "rpo_alpha", None) is not None or "sft" in self.loss_type:
            if "nll_loss" in model_output:
                metrics[f"{prefix}nll_loss"] = (
                    self.accelerator.gather_for_metrics(model_output["nll_loss"]).detach().mean().item()
                )

        return losses.mean(), metrics