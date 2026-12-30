# Modified for VersusQ. See ms-swift/MODIFICATIONS.md.
import math
import os
import re
from typing import TYPE_CHECKING, Dict, List, Union

import json

if TYPE_CHECKING:
    from swift.llm import InferRequest


class ORM:
    """Base class for synchronous outcome reward models (ORM).

    Subclasses should implement the __call__ method to compute rewards.

    Example:
        class MyReward(ORM):
            def __call__(self, completions, **kwargs) -> List[float]:
                return [1.0 if len(c) > 100 else 0.0 for c in completions]
    """

    def __call__(self, **kwargs) -> List[float]:
        raise NotImplementedError


class AsyncORM:
    """Base class for asynchronous outcome reward models (ORM).

    Use this for reward functions that involve I/O operations (e.g., API calls,
    database queries) that can benefit from async execution.

    Async reward functions are executed in parallel using asyncio.gather,
    which can significantly speed up reward computation when multiple async
    reward functions are used or when the reward function involves network calls.

    Example:
        class MyAsyncReward(AsyncORM):
            async def __call__(self, completions, **kwargs) -> List[float]:
                # Use asyncio.gather for parallel execution of all API calls
                import asyncio
                import aiohttp

                async def score_single(session, text):
                    async with session.post(api_url, json={'text': text}) as resp:
                        result = await resp.json()
                        return result['score']

                async with aiohttp.ClientSession() as session:
                    tasks = [score_single(session, c) for c in completions]
                    rewards = await asyncio.gather(*tasks)
                    return list(rewards)
    """

    async def __call__(self, **kwargs) -> List[float]:
        raise NotImplementedError


class ReactORM(ORM):

    @staticmethod
    def evaluate_action_reward(action_pred: list, action_ref: list, cand_list: list, ref_list: list):
        f1 = []
        for i in range(len(action_pred)):
            ref_action = action_ref[i]
            pred_action = action_pred[i]

            ref_input = ref_list[i]
            cand_input = cand_list[i]

            ref_is_json = False
            try:
                ref_input_json = json.loads(ref_input)
                ref_is_json = True
            except Exception:
                ref_input_json = ref_input

            cand_is_json = False
            try:
                cand_input_json = json.loads(cand_input)
                cand_is_json = True
            except Exception:
                cand_input_json = cand_input

            if ref_action != pred_action or (ref_is_json ^ cand_is_json):
                f1.append(0)
            elif not ref_is_json and not cand_is_json:
                rougel = ReactORM.evaluate_rougel([ref_input_json], [cand_input_json])
                if rougel is None or rougel < 10:
                    f1.append(0)
                elif 10 <= rougel < 20:
                    f1.append(0.1)
                else:
                    f1.append(1)
            else:
                if not isinstance(ref_input_json, dict) or not isinstance(cand_input_json, dict):
                    # This cannot be happen, but:
                    # line 62, in evaluate_action_reward
                    # for k, v in ref_input_json.items():
                    # AttributeError: 'str' object has no attribute 'items'
                    # print(f'>>>>>>ref_input_json: {ref_input_json}, cand_input_json: {cand_input_json}')
                    f1.append(0)
                    continue

                half_match = 0
                full_match = 0
                if ref_input_json == {}:
                    if cand_input_json == {}:
                        f1.append(1)
                    else:
                        f1.append(0)
                else:
                    for k, v in ref_input_json.items():
                        if k in cand_input_json.keys():
                            if cand_input_json[k] == v:
                                full_match += 1
                            else:
                                half_match += 1

                    recall = (0.5 * half_match + full_match) / (len(ref_input_json) + 1e-30)
                    precision = (0.5 * half_match + full_match) / (len(cand_input_json) + 1e-30)
                    try:
                        f1.append((2 * recall * precision) / (recall + precision))
                    except Exception:
                        f1.append(0.0)

        if f1[0] == 1.0:
            return True
        else:
            return False

    @staticmethod
    def parse_action(text):
        if 'Action Input:' in text:
            input_idx = text.rindex('Action Input:')
            action_input = text[input_idx + len('Action Input:'):].strip()
        else:
            action_input = '{}'

        if 'Action:' in text:
            action_idx = text.rindex('Action:')
            action = text[action_idx + len('Action:'):].strip()
            if 'Action Input:' in action:
                input_idx = action.index('Action Input:')
                action = action[:input_idx].strip()
        else:
            action = 'none'
        return action, action_input

    @staticmethod
    def parse_output(text):
        action, action_input = ReactORM.parse_action(text)
        return action, action_input

    def __call__(self, infer_requests: List[Union['InferRequest', Dict]], solution: List[str], **kwargs) -> List[float]:
        rewards = []
        if not isinstance(infer_requests[0], str):
            predictions = [request['messages'][-1]['content'] for request in infer_requests]
        else:
            predictions = infer_requests
        for prediction, ground_truth in zip(predictions, solution):
            if prediction.endswith('Observation:'):
                prediction = prediction[:prediction.index('Observation:')].strip()
            action_ref = []
            action_input_ref = []
            action_pred = []
            action_input_pred = []
            reference = ground_truth
            prediction = prediction.replace('<|endoftext|>', '').replace('<|im_end|>', '').strip()
            ref_action, ref_input = ReactORM.parse_output(reference)
            pred_action, pred_input = ReactORM.parse_output(prediction)
            action_ref.append(ref_action)
            action_input_ref.append(ref_input)
            if pred_action is None:
                action_pred.append('none')
            else:
                action_pred.append(pred_action)

            if pred_input is None:
                action_input_pred.append('{}')
            else:
                action_input_pred.append(pred_input)

            reward = ReactORM.evaluate_action_reward(action_pred, action_ref, action_input_pred, action_input_ref)
            rewards.append(float(reward))
        return rewards

    @staticmethod
    def evaluate_rougel(cand_list: list, ref_list: list):
        if len(ref_list) == 0:
            return None
        try:
            from rouge import Rouge
            rouge = Rouge()
            rouge_score = rouge.get_scores(hyps=cand_list, refs=ref_list, avg=True)
            rougel = rouge_score['rouge-l']['f']
            return rougel
        except Exception:
            return None


class MathORM(ORM):

    def __init__(self):
        from transformers.utils import strtobool
        self.use_opencompass = strtobool(os.environ.get('USE_OPENCOMPASS_EVALUATOR', 'False'))
        if self.use_opencompass:
            from opencompass.datasets.math import MATHEvaluator
            self.evaluator = MATHEvaluator()

    @staticmethod
    def check_terminate(answers: Union[str, List[str]]) -> List[bool]:
        if isinstance(answers, str):
            answers = [answers]
        results = []
        for answer in answers:
            results.append('\\boxed' in answer)
        return results

    @staticmethod
    def extract_boxed_result(text):
        pattern = r'\\boxed{([^}]*)}'
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()
        else:
            return text

    @staticmethod
    def clean_latex(latex_str):
        latex_str = re.sub(r'\\\(|\\\)|\\\[|\\]', '', latex_str)
        latex_str = latex_str.replace('}}', '}').replace('{', '').replace('}', '')
        return latex_str.strip()

    @staticmethod
    def parse_expression(latex_str):
        from sympy import simplify
        from sympy.parsing.latex import parse_latex
        try:
            expr = parse_latex(latex_str)
            return simplify(expr)
        except Exception:
            return None

    @staticmethod
    def compare_consecutive(first, second):
        cleaned_list = [MathORM.clean_latex(latex) for latex in [first, second]]
        parsed_exprs = [MathORM.parse_expression(latex) for latex in cleaned_list]
        if hasattr(parsed_exprs[0], 'equals') and hasattr(parsed_exprs[1], 'equals'):
            value = parsed_exprs[0].equals(parsed_exprs[1])
        else:
            value = parsed_exprs[0] == parsed_exprs[1]
        if value is None:
            value = False
        return value

    def __call__(self, infer_requests: List[Union['InferRequest', Dict]], ground_truths: List[str],
                 **kwargs) -> List[float]:
        rewards = []
        predictions = [request.messages[-1]['content'] for request in infer_requests]
        for prediction, ground_truth in zip(predictions, ground_truths):
            if '# Answer' in prediction:
                prediction = prediction.split('# Answer')[1]
            if '# Answer' in ground_truth:
                ground_truth = ground_truth.split('# Answer')[1]
            prediction = prediction.strip()
            ground_truth = ground_truth.strip()
            prediction = MathORM.extract_boxed_result(prediction)
            ground_truth = MathORM.extract_boxed_result(ground_truth)
            if self.use_opencompass:
                reward = self.evaluator.is_equiv(prediction, ground_truth)
            else:
                reward = MathORM.compare_consecutive(prediction, ground_truth)
            rewards.append(float(reward))
        return rewards


class MathAccuracy(ORM):

    def __init__(self):
        import importlib.util
        assert importlib.util.find_spec('math_verify') is not None, (
            'The math_verify package is required but not installed. '
            "Please install it using 'pip install math_verify'.")

    def __call__(self, completions, solution, **kwargs) -> List[float]:
        from latex2sympy2_extended import NormalizationConfig
        from math_verify import LatexExtractionConfig, parse, verify
        rewards = []
        for content, sol in zip(completions, solution):
            content_match = re.search(r'<answer>(.*?)</answer>', content, re.DOTALL)
            content_to_parse = content_match.group(1).strip() if content_match else content
            has_answer_tag = content_match is not None

            sol_match = re.search(r'<answer>(.*?)</answer>', sol, re.DOTALL)
            sol_to_parse = sol_match.group(1).strip() if sol_match else sol

            gold_parsed = parse(sol_to_parse, extraction_mode='first_match')
            if len(gold_parsed) != 0:
                if has_answer_tag:
                    answer_parsed = parse(content_to_parse, extraction_mode='first_match')
                else:
                    answer_parsed = parse(
                        content_to_parse,
                        extraction_config=[
                            LatexExtractionConfig(
                                normalization_config=NormalizationConfig(
                                    nits=False,
                                    malformed_operators=False,
                                    basic_latex=True,
                                    boxed=True,
                                    units=True,
                                ),
                                boxed_match_priority=0,
                                try_extract_without_anchor=False,
                            )
                        ],
                        extraction_mode='first_match',
                    )
                try:
                    reward = float(verify(gold_parsed, answer_parsed))
                except Exception:
                    reward = 0.0
            else:
                # If the gold solution is not parseable, we reward 0 to skip this example
                reward = 0.0
            rewards.append(reward)
        return rewards


class Format(ORM):

    def __call__(self, completions, **kwargs) -> List[float]:
        """Reward function that checks if the completion has a specific format."""
        # Supports two rollout termination styles:
        # 1) the classic `<think>...</think><answer>...</answer>`
        # 2) stopping right at `<answer>`; the reward side then appends the placeholder `0`
        pattern = r'^<think>.*?</think>\s*<answer>(?:.*?</answer>)?$'
        matches = [re.match(pattern, content, re.DOTALL | re.MULTILINE) for content in completions]
        return [1.0 if match else 0.0 for match in matches]


class ChoiceAccuracy(ORM):

    @staticmethod
    def _extract_choice(text: str) -> Union[str, None]:
        if not text:
            return None
        match = re.search(r'\bvideo\s*([12])\b', text, re.IGNORECASE)
        if match:
            return match.group(1)
        return None

    def __call__(self, completions, solution, **kwargs) -> List[float]:
        rewards = []
        for completion, gold in zip(completions, solution):
            pred_choice = self._extract_choice(completion)
            gold_choice = self._extract_choice(gold)
            rewards.append(1.0 if pred_choice is not None and pred_choice == gold_choice else 0.0)
        return rewards


class ChoiceAnswerAccuracy(ORM):
    """ORM that extracts the answer from <answer></answer> tags,
    then compares the video choice (Video 1 / Video 2) with the ground truth."""

    @staticmethod
    def _extract_from_answer_tag(text: str) -> str:
        if not text:
            return text
        match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
        return match.group(1).strip() if match else text

    @staticmethod
    def _extract_choice(text: str) -> Union[str, None]:
        if not text:
            return None
        match = re.search(r'\bvideo\s*([12])\b', text, re.IGNORECASE)
        return match.group(1) if match else None

    def __call__(self, completions, solution, **kwargs) -> List[float]:
        rewards = []
        for completion, gold in zip(completions, solution):
            answer_text = self._extract_from_answer_tag(completion)
            pred_choice = self._extract_choice(answer_text)
            gold_choice = self._extract_choice(gold)
            rewards.append(1.0 if pred_choice is not None and pred_choice == gold_choice else 0.0)
        return rewards


class MarginMSEReward(ORM):
    """ORM that computes a reward using exponential decay on squared error.

    The model is expected to output a numeric value (the predicted score difference
    between Video 1 and Video 2, ranging from -4 to 4). The ground-truth margin is
    provided as a float string in the ``solution`` field.

    The reward is calculated as:
        reward = exp(-alpha * (pred - gt)^2)

    This maps a perfect prediction to reward 1.0, with smooth exponential decay
    as the error increases. The decay speed is controlled by ``alpha``.

    Example rewards (alpha=1.0):
        error=0.0  => reward=1.000
        error=0.5  => reward=0.779
        error=1.0  => reward=0.368
        error=2.0  => reward=0.018

    Args:
        alpha: Decay rate controlling how fast the reward drops with error.
            Larger alpha = stricter penalty. Default is 1.0.
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    @staticmethod
    def _extract_from_answer_tag(text: str) -> str:
        """Extract content from <answer>...</answer> tags."""
        if not text:
            return text
        match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
        return match.group(1).strip() if match else text

    @staticmethod
    def _extract_number(text: str):
        """Extract the first numeric value (int or float, possibly negative) from text.
        Returns float or None if no number is found."""
        if not text:
            return None
        match = re.search(r'-?\d+\.?\d*', text)
        if match:
            return float(match.group())
        return None

    def __call__(self, completions, solution, **kwargs) -> List[float]:
        rewards = []
        for completion, gt_str in zip(completions, solution):
            # Parse ground-truth margin
            try:
                gt_margin = float(gt_str)
            except (ValueError, TypeError):
                # If gt is not parseable, give 0 reward to skip
                rewards.append(0.0)
                continue

            # Extract predicted margin from model output
            answer_text = self._extract_from_answer_tag(completion)
            pred_margin = self._extract_number(answer_text)

            if pred_margin is None:
                # Model didn't output a valid number => worst reward
                rewards.append(0.0)
                continue

            # Clamp prediction to valid range
            pred_margin = max(-4.0, min(4.0, pred_margin))

            # Compute exponential decay reward: exp(-alpha * (pred - gt)^2)
            squared_error = (pred_margin - gt_margin) ** 2
            reward = math.exp(-self.alpha * squared_error)
            rewards.append(reward)
        return rewards


class SignMatchReward(ORM):
    """ORM that rewards based on whether the predicted value has the same sign as the ground truth.

    The model is expected to output a numeric value. The ground-truth value is
    provided as a float string in the ``solution`` field.

    Reward rules:
        - If both predicted and ground-truth values have the same sign
          (both positive, both negative, or both zero), reward = 1.0
        - If their signs differ, reward = 0.0
        - If the predicted value cannot be parsed, reward = 0.0

    Sign is determined by:
        - positive: value > 0
        - negative: value < 0
        - zero: value == 0
    """

    @staticmethod
    def _extract_from_answer_tag(text: str) -> str:
        """Extract content from <answer>...</answer> tags."""
        if not text:
            return text
        match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
        return match.group(1).strip() if match else text

    @staticmethod
    def _extract_number(text: str):
        """Extract the first numeric value (int or float, possibly negative) from text.
        Returns float or None if no number is found."""
        if not text:
            return None
        match = re.search(r'-?\d+\.?\d*', text)
        if match:
            return float(match.group())
        return None

    @staticmethod
    def _get_sign(value: float) -> int:
        """Return the sign of a value: 1 for positive, -1 for negative, 0 for zero."""
        if value > 0:
            return 1
        elif value < 0:
            return -1
        else:
            return 0

    def __call__(self, completions, solution, **kwargs) -> List[float]:
        rewards = []
        for completion, gt_str in zip(completions, solution):
            # Parse ground-truth value
            try:
                gt_value = float(gt_str)
            except (ValueError, TypeError):
                # If gt is not parseable, give 0 reward to skip
                rewards.append(0.0)
                continue

            # Extract predicted value from model output
            answer_text = self._extract_from_answer_tag(completion)
            pred_value = self._extract_number(answer_text)

            if pred_value is None:
                # Model didn't output a valid number => worst reward
                rewards.append(0.0)
                continue

            # Compare signs: same sign => 1.0, different sign => 0.0
            if self._get_sign(pred_value) == self._get_sign(gt_value):
                rewards.append(1.0)
            else:
                rewards.append(0.0)
        return rewards


class ReActFormat(ORM):

    def __call__(self, completions, **kwargs) -> List[float]:
        """Reward function that checks if the completion has a specific format."""
        pattern = r'^<think>.*?</think>\s*Action:.*?Action Input:.*?$'
        matches = [re.match(pattern, content, re.DOTALL | re.MULTILINE) for content in completions]
        return [1.0 if match else 0.0 for match in matches]


class CosineReward(ORM):
    # https://arxiv.org/abs/2502.03373
    def __init__(self,
                 cosine_min_len_value_wrong: float = -0.5,
                 cosine_max_len_value_wrong: float = 0.0,
                 cosine_min_len_value_correct: float = 1.0,
                 cosine_max_len_value_correct: float = 0.5,
                 cosine_max_len: int = 1000,
                 accuracy_orm=None):
        self.min_len_value_wrong = cosine_min_len_value_wrong
        self.max_len_value_wrong = cosine_max_len_value_wrong
        self.min_len_value_correct = cosine_min_len_value_correct
        self.max_len_value_correct = cosine_max_len_value_correct
        self.max_len = cosine_max_len
        self.accuracy_orm = accuracy_orm or MathAccuracy()

    @staticmethod
    def cosfn(t, T, min_value, max_value):
        import math
        return max_value - (max_value - min_value) * (1 - math.cos(t * math.pi / T)) / 2

    def __call__(self, completions, solution, **kwargs) -> List[float]:
        acc_rewards = self.accuracy_orm(completions, solution, **kwargs)
        response_token_ids = kwargs.get('response_token_ids')
        rewards = []
        for ids, acc_reward in zip(response_token_ids, acc_rewards):
            is_correct = acc_reward >= 1.
            if is_correct:
                # Swap min/max for correct answers
                min_value = self.max_len_value_correct
                max_value = self.min_len_value_correct
            else:
                min_value = self.max_len_value_wrong
                max_value = self.min_len_value_wrong
            gen_len = len(ids)
            reward = self.cosfn(gen_len, self.max_len, min_value, max_value)
            rewards.append(reward)
        return rewards


class RepetitionPenalty(ORM):
    # https://arxiv.org/abs/2502.03373
    def __init__(self, repetition_n_grams: int = 3, repetition_max_penalty: float = -1.0):
        self.ngram_size = repetition_n_grams
        self.max_penalty = repetition_max_penalty

    @staticmethod
    def zipngram(text: str, ngram_size: int):
        words = text.lower().split()
        return zip(*[words[i:] for i in range(ngram_size)])

    def __call__(self, completions, **kwargs) -> List[float]:
        """
        reward function the penalizes repetitions

        Args:
            completions: List of model completions
        """
        rewards = []
        for completion in completions:
            if completion == '':
                rewards.append(0.0)
                continue
            if len(completion.split()) < self.ngram_size:
                rewards.append(0.0)
                continue

            ngrams = set()
            total = 0
            for ng in self.zipngram(completion, self.ngram_size):
                ngrams.add(ng)
                total += 1

            scaling = 1 - len(ngrams) / total
            reward = scaling * self.max_penalty
            rewards.append(reward)
        return rewards


class SoftOverlong(ORM):

    def __init__(self, soft_max_length, soft_cache_length):
        assert soft_cache_length < soft_max_length
        self.soft_max_length = soft_max_length
        self.soft_cache_length = soft_cache_length

    def __call__(self, completions, **kwargs) -> List[float]:
        rewards = []
        response_token_ids = kwargs.get('response_token_ids')
        for ids in response_token_ids:
            completion_length = len(ids)
            expected_len = self.soft_max_length - self.soft_cache_length
            exceed_len = completion_length - expected_len
            rewards.append(min(-exceed_len / self.soft_cache_length, 0))
        return rewards


def ends_with_answer_tag(ids, mask, tag, tokenizer):
    """Match a terminal <answer> entirely within the assistant's supervised tokens."""
    if not ids or len(ids) != len(mask) or not mask[-1]:
        return False
    if ids[-len(tag):] == tag and all(mask[-len(tag):]):
        return True
    # Qwen can merge a leading space or punctuation with '<'. Decode only the
    # contiguous assistant suffix, so an example in the prompt cannot match.
    start = len(ids)
    while start and mask[start - 1] and len(ids) - start < len('<answer>'):
        start -= 1
    return tokenizer.decode(ids[start:]).endswith('<answer>')


class MarginRegressionMSEReward(ORM):
    """ORM that computes reward via the regression head attached to the policy model.

    Workflow (per completion):
      1. Tokenize the full prompt+completion with the trainer's tokenizer.
      2. Run a forward pass through the policy model (in eval / no_grad mode).
      3. Verify the assistant reply ends in ``<answer>0``.
      4. Extract the cached hidden state at the explicit ``0`` query.
      5. Pass the hidden state through ``model._margin_regression_head`` -> scalar pred.
      6. reward = exp(-alpha * (pred - gt)^2)

    The ground-truth margin is read from the ``solution`` field (float string).

    This ORM requires a ``trainer`` reference to access the model and tokenizer.
    The ``_prepare_rewards`` method in the GRPO trainer automatically passes it
    when the ORM's ``__init__`` signature contains a ``trainer`` parameter.

    Args:
        trainer: The GRPO trainer instance (provides .model, .processing_class, .template, etc.).
        alpha: Decay rate for the exponential reward. Default 1.0.
    """

    def __init__(self, trainer=None, alpha: float = 1.0):
        self.trainer = trainer
        self.alpha = alpha
        self._answer_token_ids = None  # lazily resolved: list of token ids for '<answer>'
        self._call_count = 0  # debug: log first N calls

    def _get_answer_token_ids(self):
        """Resolve the token ids for '<answer>' once and cache them.
        Returns a list of token ids (may be length 1 or more)."""
        if self._answer_token_ids is not None:
            return self._answer_token_ids
        tokenizer = self.trainer.processing_class
        self._answer_token_ids = tokenizer.encode('<answer>', add_special_tokens=False)
        return self._answer_token_ids

    def _query_position(self, encoded, query):
        """Require an explicit, supervised <answer>0 at the end of the final reply."""
        ids, labels = encoded.get('input_ids'), encoded.get('labels')
        if ids is None or labels is None or not len(ids) or len(ids) != len(labels):
            return None
        # Only inspect the short suffix. The prompt can contain examples of the same tag.
        width = max(len(query), len('<answer>0'))
        suffix = [int(t) for t in ids[-width:]]
        targets = [int(t) for t in labels[-width:]]
        if suffix[-1] != query[-1] or targets[-1] != query[-1]:
            return None
        mask = [x == y for x, y in zip(suffix[:-1], targets[:-1])]
        if ends_with_answer_tag(suffix[:-1], mask, query[:-1], self.trainer.processing_class):
            return len(ids) - 1
        return None

    def __call__(self, completions, solution, **kwargs) -> List[float]:
        import torch
        from copy import deepcopy
        from peft import PeftModel
        import logging
        _logger = logging.getLogger(__name__)

        self._call_count += 1
        _debug_this_call = (self._call_count <= 5)

        if _debug_this_call:
            _logger.info(f'\n{"="*80}')
            _logger.info(f'[MarginRegressionMSEReward] call #{self._call_count}')
            _logger.info(f'  num completions: {len(completions)}')
            _logger.info(f'  num solutions:   {len(solution)}')
            _logger.info(f'  kwargs keys:     {list(kwargs.keys())}')
            _logger.info(f'{"="*80}')

        trainer = self.trainer
        model = trainer.model
        tokenizer = trainer.processing_class
        template = trainer.template

        # Unwrap DeepSpeed / FSDP wrappers to get the actual model
        unwrapped = trainer.accelerator.unwrap_model(model)
        if isinstance(unwrapped, PeftModel):
            unwrapped = unwrapped.model

        reg_head = getattr(unwrapped, '_margin_regression_head', None)
        if reg_head is None:
            raise RuntimeError(
                'MarginRegressionMSEReward: _margin_regression_head not found on model. '
                'Check that the SFT checkpoint contains _margin_regression_head.* weights '
                'and that the trainer loaded the head.')

        answer_token_ids = self._get_answer_token_ids()

        # Retrieve batched messages from kwargs
        all_messages = kwargs.get('messages', None)

        # Pre-compute placeholder token id
        placeholder = tokenizer.encode('0', add_special_tokens=False)
        if not answer_token_ids or len(placeholder) != 1:
            raise ValueError('margin_regression_mse requires a nonempty <answer> tag and single-token 0')
        query = answer_token_ids + placeholder

        # ====================================================================
        # BATCHED forward pass: encode all samples first, then do ONE batched
        # forward pass (or a few mini-batches) instead of per-sample forward.
        # This dramatically reduces wall-clock time and prevents NCCL timeout
        # caused by rank-level compute skew in multi-node GRPO training.
        # ====================================================================

        n_samples = len(completions)
        # Pre-parse all ground-truth margins and prepare encoded samples
        gt_margins = []       # float or None for each sample
        encoded_list = []     # encoded dict or None for each sample
        answer_positions = [] # int or None for each sample

        from swift.llm import to_device

        for idx, (completion, gt_str) in enumerate(zip(completions, solution)):
            # Parse ground-truth
            try:
                gt_margin = float(gt_str)
            except (ValueError, TypeError):
                gt_margins.append(None)
                encoded_list.append(None)
                answer_positions.append(None)
                continue
            gt_margins.append(gt_margin)

            # Truncate completion to <answer>0
            answer_text_pos = completion.find('<answer>')
            if answer_text_pos >= 0:
                truncated_completion = completion[:answer_text_pos + len('<answer>')] + '0'
            else:
                truncated_completion = completion + '<answer>0'

            # Build sample data
            sample_data = {}
            if all_messages is not None and idx < len(all_messages):
                sample_data['messages'] = deepcopy(all_messages[idx])
            else:
                gt_margins[-1] = None
                encoded_list.append(None)
                answer_positions.append(None)
                continue

            if not sample_data['messages'] or sample_data['messages'][-1]['role'] != 'assistant':
                encoded_list.append(None)
                answer_positions.append(None)
                continue
            sample_data['messages'][-1]['content'] = truncated_completion
            # Keep the query at the end, without the template's chat suffix.
            sample_data['add_eos'] = False

            for mm_key in ['images', 'videos', 'audios']:
                mm_values = kwargs.get(mm_key, None)
                if mm_values is not None and idx < len(mm_values) and mm_values[idx] is not None:
                    sample_data[mm_key] = mm_values[idx]

            try:
                encoded = template.encode(sample_data)
            except Exception as e:
                _logger.warning(f'  [sample {idx}] template.encode failed: {e}, falling back to 0.0 reward')
                gt_margins[-1] = None
                encoded_list.append(None)
                answer_positions.append(None)
                continue

            encoded_list.append(encoded)

            answer_positions.append(self._query_position(encoded, query))

        # Collect valid indices for batched forward
        valid_indices = [i for i in range(n_samples)
                         if gt_margins[i] is not None and encoded_list[i] is not None and answer_positions[i] is not None]

        # Initialize rewards with 0.0
        rewards = [0.0] * n_samples

        if not valid_indices:
            if _debug_this_call:
                _logger.info(f'  [call #{self._call_count}] no valid samples, returning all 0.0')
            return rewards

        was_training = model.training
        model.eval()

        try:
            with torch.no_grad():
                # Process in mini-batches to control memory
                mini_batch_size = int(os.environ.get('MARGIN_REGRESSION_BATCH_SIZE', '4'))
                for batch_start in range(0, len(valid_indices), mini_batch_size):
                    batch_indices = valid_indices[batch_start:batch_start + mini_batch_size]
                    batch_encoded = [encoded_list[i] for i in batch_indices]

                    try:
                        batch_inputs = to_device(
                            template.data_collator(batch_encoded), trainer.accelerator.device)
                    except Exception as e:
                        _logger.warning(f'  [mini-batch {batch_start}] data_collator failed: {e}')
                        continue

                    input_ids = batch_inputs.get('input_ids')
                    if input_ids is None or input_ids.numel() == 0:
                        continue

                    # Forward pass — single batched call instead of per-sample
                    forward_kwargs = {k: v for k, v in batch_inputs.items()
                                      if k not in ('labels', 'loss_scale', '_extra_kwargs', 'add_eos') and v is not None}
                    forward_kwargs['use_cache'] = False
                    outputs = model(**forward_kwargs)

                    # Get cached hidden states
                    cached_hs = getattr(unwrapped, '_cached_hidden_states', None)
                    if cached_hs is None:
                        if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
                            cached_hs = outputs.hidden_states[-1]
                        else:
                            continue

                    # Extract hidden states at answer positions for each sample in mini-batch
                    hs_list = []
                    gt_list = []
                    reward_indices = []  # maps into the original rewards list

                    for local_idx, global_idx in enumerate(batch_indices):
                        answer_pos = answer_positions[global_idx]
                        if answer_pos is None or local_idx >= cached_hs.shape[0]:
                            continue
                        if cached_hs.shape[1] != input_ids.shape[1]:
                            continue
                        if template.padding_side == 'left':
                            answer_pos += input_ids.shape[1] - len(encoded_list[global_idx]['input_ids'])
                        if (not 0 <= answer_pos < input_ids.shape[1]
                                or input_ids[local_idx, answer_pos].item() != query[-1]):
                            continue
                        hs_list.append(cached_hs[local_idx, answer_pos, :])
                        gt_list.append(gt_margins[global_idx])
                        reward_indices.append(global_idx)

                    if not hs_list:
                        continue

                    # Batched regression head forward
                    hs_batch = torch.stack(hs_list, dim=0)  # [N, hidden_dim]
                    preds = reg_head(hs_batch).squeeze(-1)   # [N]
                    targets = torch.tensor(gt_list, dtype=preds.dtype, device=preds.device)

                    # Compute rewards: exp(-alpha * (pred - gt)^2)
                    squared_errors = (preds - targets) ** 2
                    batch_rewards = torch.exp(-self.alpha * squared_errors)

                    for ri, global_idx in enumerate(reward_indices):
                        rewards[global_idx] = batch_rewards[ri].item()

                    if _debug_this_call and batch_start == 0:
                        for ri, global_idx in enumerate(reward_indices[:3]):
                            _logger.info(
                                f'  [sample {global_idx}] gt={gt_list[ri]:.4f}, '
                                f'pred={preds[ri].item():.4f}, reward={batch_rewards[ri].item():.4f}')

        finally:
            if was_training:
                model.train()

        if _debug_this_call:
            _logger.info(f'  [call #{self._call_count}] final rewards (first 10): {rewards[:10]}')
            _logger.info(f'{"="*80}\n')

        return rewards


orms = {
    'toolbench': ReactORM,
    'math': MathORM,
    'accuracy': MathAccuracy,
    'format': Format,
    'choice_accuracy': ChoiceAccuracy,
    'choice_answer_accuracy': ChoiceAnswerAccuracy,
    'margin_mse': MarginMSEReward,
    'margin_regression_mse': MarginRegressionMSEReward,
    'sign_match': SignMatchReward,
    'react_format': ReActFormat,
    'cosine': CosineReward,
    'repetition': RepetitionPenalty,
    'soft_overlong': SoftOverlong,
}
