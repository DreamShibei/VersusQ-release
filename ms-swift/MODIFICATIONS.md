# Modifications to ms-swift for VersusQ

This is a modified distribution of [ms-swift](https://github.com/modelscope/ms-swift) version `3.13.0.dev0` under [Apache-2.0](LICENSE). The bundled package provides the model, template and trainer used by the [VersusQ launchers](../train/README.md).

## Added

- `swift/llm/model/model/slowfast_motion.py` provides the SlowFast R50 encoder, the motion projector, `MotionManifest` and the index encoding for vLLM rollouts. The motion encoder adapts the fast pathway from [VQA²](https://github.com/Q-Future/Visual-Question-Answering-for-Video-Quality-Assessment) ([upstream license](https://github.com/Q-Future/Visual-Question-Answering-for-Video-Quality-Assessment/blob/main/LICENSE)).
- `swift/plugin/loss_scale/config/cot_regression.json` (and `answer_boost.json`, `think_distill.json`) controls the loss scale. `cot_regression` marks which tokens use next-token prediction loss.

## Modified

| File | What changed |
|---|---|
| `swift/llm/model/model/qwen.py` | Attach SlowFast and the motion MLP. Restore indexed checkpoint components and replace plain motion placeholders on the training forward path. |
| `swift/llm/template/template/qwen.py` | Append one block to each complete video. Forward raw frames and cached features in video order. Append indexed motion blocks after intact vLLM video placeholders. During default evaluation, repeat frames from short clips to maintain 16 visual frames and 64 motion tokens. |
| `swift/llm/train/tuner.py` | Keep the SlowFast trunk frozen during full training. |
| `swift/plugin/loss.py` | Combine next-token prediction for the rationale with MSE regression on the `0` after `<answer>`. |
| `swift/plugin/orm.py` | Read the final assistant `<answer>0` query to compute `margin_regression_mse`. Score the response format separately. |
| `swift/trainers/mixin.py` | Set separate learning rates for the regression head and motion MLP during hybrid training. |
| `swift/trainers/rlhf_trainer/grpo_trainer.py` | Load the SFT regression head and train it using the auxiliary loss. Append `0` after the terminal `<answer>` and exclude the added token from the policy loss. |
| `swift/trainers/rlhf_trainer/rollout_mixin.py`, `swift/trainers/trainers.py`, `swift/llm/argument/rlhf_args.py`, `swift/plugin/loss_scale/loss_scale.py` | Publish `motion_mlp` weights atomically via `MOTION_MLP_STATE` after each weight sync. Configure stop words and training arguments. |
| `swift/llm/template/template/internvl.py`, `swift/trainers/rlhf_trainer/dpo_trainer.py`, `swift/megatron/trainers/*` | These changes are outside the SFT and MC-GRPO paths used by the VersusQ launchers. |

## Environment variables introduced

`VERSUSQ_REQUIRE_MOTION_WEIGHTS`, `VERSUSQ_VLLM_PLUGIN`, `USE_MOTION_ENCODER`, `MOTION_FRAME_SIZE`, `MOTION_MAX_FRAMES`, `MOTION_TOKEN_ID`, `MOTION_IDX_BASE`, `MOTION_MLP_LR`, `MOTION_MLP_LAYERNORM`, `MOTION_FEATURE_DIR`, `MOTION_MANIFEST`, `MOTION_MLP_STATE`, `MARGIN_REGRESSION_{LOSS,BETA,MLP_HIDDEN,DROPOUT,HEAD_LR}`, `HYBRID_COT_{NTP,REG}_WEIGHT`, `GRPO_TRAIN_REGRESSION_HEAD` (default 1), `GRPO_REGRESSION_AUX_WEIGHT` (default 0.1). See [train/env.sh](../train/env.sh).
