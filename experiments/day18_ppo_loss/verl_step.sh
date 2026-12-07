#!/usr/bin/env bash
# Day 18: ONE real verl PPO (GRPO) run on one GPU, a few steps, traced. Colocated actor + rollout (vLLM) + reference
# in one worker group (hybrid engine), Qwen2.5-0.5B-Instruct on GSM8K with verl's rule-based reward.
#   bash experiments/day18_ppo_loss/verl_step.sh OUT_DIR [steps] [extra hydra overrides ...]
# GSM8K reward: reward_flexible.py (verl's scorer, flexible mode). Sampling at TEMP (default 0.7), responses up to
# MAX_RESP tokens (default 512).
# Writes OUT_DIR/verl_stdout.log (verl's console metrics, one line per step) and OUT_DIR/trace/*.jsonl (the
# trace hooks in verl_trace.py, loaded into every Ray worker through PYTHONPATH + sitecustomize).
set -Eeuo pipefail
OUT=${1:?usage: verl_step.sh OUT_DIR [steps] [overrides...]}
STEPS=${2:-3}
shift 2 || shift $#
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
VERL_PY=${VERL_PY:-/workspace/venv-verl/bin/python}
DATA=${DATA:-/workspace/data/gsm8k}
export HF_HOME=${HF_HOME:-/workspace/.hf_home}
MODEL=${MODEL:-$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/* | head -1)}
mkdir -p "$OUT/trace"
OUT=$(cd "$OUT" && pwd)
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 WANDB_MODE=disabled \
    TOKENIZERS_PARALLELISM=false RAY_USAGE_STATS_ENABLED=0 RAY_DEDUP_LOGS=0 PYTHONUNBUFFERED=1
# The container sees 128 CPUs but allows 3,840 threads (cgroup pids.max) and 15.36 CPUs: thread pools sized for 128
# CPUs in every Ray worker and dataloader process hit the thread limit (pthread_create EAGAIN, Appendix B).
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} RAYON_NUM_THREADS=4
# The trace hooks: hook/ holds sitecustomize.py, which imports verl_trace in every Python process that has
# DAY18_TRACE_DIR set (the driver and every Ray worker inherit the environment below via runtime_env).
export DAY18_TRACE_DIR="$OUT/trace" PYTHONPATH="$HERE/hook:$HERE${PYTHONPATH:+:$PYTHONPATH}"
cd "$OUT"
# verl's TaskRunnerV1 sets OMP_NUM_THREADS and torch.set_num_threads to available_physical_cores(), which counts the
# CPUs in the process's affinity mask (128 here), whatever OMP_NUM_THREADS says. Pin the whole job (driver, raylet and
# every Ray worker inherit the mask) to as many CPUs as the quota allows, so that count is honest.
PIN_CPUS=${PIN_CPUS:-0-15}
taskset -c "$PIN_CPUS" "$VERL_PY" -m verl.trainer.main_ppo \
    data.train_files="$DATA/train.parquet" data.val_files="$DATA/test.parquet" \
    data.train_batch_size=8 data.max_prompt_length=512 data.max_response_length=${MAX_RESP:-512} \
    data.filter_overlong_prompts=True data.truncation=error data.shuffle=False data.seed=0 \
    data.dataloader_num_workers=2 \
    algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
    algorithm.rollout_correction.rollout_is=token algorithm.rollout_correction.rollout_is_threshold=2.0 \
    actor_rollout_ref.model.path="$MODEL" \
    actor_rollout_ref.model.use_remove_padding=True \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.ppo_epochs=1 actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.temperature=${TEMP:-0.7} actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    reward.custom_reward_function.path="$HERE/reward_flexible.py" reward.custom_reward_function.name=compute_score \
    trainer.logger='["console"]' trainer.project_name=day18 trainer.experiment_name=verl_step \
    trainer.n_gpus_per_node=1 trainer.nnodes=1 trainer.total_training_steps="$STEPS" \
    trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=-1 \
    trainer.default_local_dir="$OUT/ckpt" \
    ray_kwargs.ray_init.num_cpus="${RAY_CPUS:-14}" \
    transfer_queue.backend.SimpleStorage.num_data_storage_units=2 \
    "$@" 2>&1 | tee "$OUT/verl_stdout.log"
exit "${PIPESTATUS[0]}"
