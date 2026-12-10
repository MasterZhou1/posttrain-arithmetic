"""Clean ``verl==0.8.0`` command builders for the paper's training protocols (Table 9, Section 6.3, Appendix A).

All recipes use standard public Hugging Face models (``Qwen/Qwen3-0.6B``,
``Qwen/Qwen3-1.7B``, ``Qwen/Qwen3-8B``), reasoning mode disabled
(``enable_thinking=false``), learning rate ``1e-6``, and ``2048``-token responses.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProtocolConfig:
    """Hyperparameters for Protocol 1 and Protocol 2 (Table 9)."""

    name: str
    prompt_batch_size: int
    ppo_mini_batch_size: int
    epochs: int
    rollouts_per_prompt: int = 8
    max_prompt_length: int = 1536
    max_response_length: int = 2048
    learning_rate: float = 1e-6
    save_freq_steps: int = 516


PROTOCOL_1 = ProtocolConfig(
    name="protocol_1",
    prompt_batch_size=7,
    ppo_mini_batch_size=7,
    epochs=2,
    save_freq_steps=516,
)
PROTOCOL_2 = ProtocolConfig(
    name="protocol_2",
    prompt_batch_size=28,
    ppo_mini_batch_size=7,
    epochs=1,
    save_freq_steps=129,  # 129 collections = 516 optimizer updates
)


def build_sft_command(
    *,
    base_model: str,
    train_parquet: str,
    output_dir: str,
    seed: int,
    n_gpus: int = 8,
    python_bin: str = "torchrun",
) -> list[str]:
    """Build the 516-step SFT command shared by both protocols (batch 56, lr 1e-6)."""
    return [
        python_bin,
        f"--nproc_per_node={n_gpus}",
        "-m",
        "verl.trainer.fsdp_sft_trainer",
        f"model.partial_pretrain={base_model}",
        f"data.train_files={train_parquet}",
        "data.train_batch_size=56",
        "data.micro_batch_size_per_gpu=1",
        "data.max_length=3584",
        "optim.lr=1e-6",
        "trainer.total_epochs=2",
        f"trainer.default_local_dir={output_dir}",
        f"+data.seed={seed}",
        f"engine.seed={seed}",
    ]


def build_rlvr_command(
    *,
    init_model: str,
    train_parquet: str,
    output_dir: str,
    seed: int,
    domain: str = "math",
    n_gpus: int = 8,
    python_bin: str = "python3",
) -> list[str]:
    """Build the GRPO RLVR command (Protocol 1: 4,128 updates, 8 rollouts/prompt)."""
    cfg = PROTOCOL_1
    cmd = [
        python_bin,
        "-m",
        "verl.trainer.main_ppo",
        "algorithm.adv_estimator=grpo",
        f"actor_rollout_ref.model.path={init_model}",
        f"data.train_files={train_parquet}",
        f"data.train_batch_size={cfg.prompt_batch_size}",
        "data.shuffle=false",
        "data.apply_chat_template_kwargs.enable_thinking=false",
        f"data.max_prompt_length={cfg.max_prompt_length}",
        f"data.max_response_length={cfg.max_response_length}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={cfg.ppo_mini_batch_size}",
        f"actor_rollout_ref.actor.optim.lr={cfg.learning_rate}",
        f"actor_rollout_ref.rollout.n={cfg.rollouts_per_prompt}",
        "actor_rollout_ref.actor.use_kl_loss=false",
        "algorithm.use_kl_in_reward=false",
        "distillation.enabled=false",
        f"trainer.total_epochs={cfg.epochs}",
        f"trainer.save_freq={cfg.save_freq_steps}",
        f"trainer.n_gpus_per_node={n_gpus}",
        f"trainer.default_local_dir={output_dir}",
        f"actor_rollout_ref.rollout.seed={seed}",
    ]
    if domain == "code":
        cmd += [
            "custom_reward_function.path=posttrain_arithmetic.scoring",
            "custom_reward_function.name=verl_code_reward",
        ]
    return cmd


def build_opd_command(
    *,
    student_model: str,
    teacher_model: str,
    train_parquet: str,
    output_dir: str,
    seed: int,
    protocol: str = "protocol_2",
    signal_mode: str = "full",
    n_gpus: int = 8,
    python_bin: str = "python3",
) -> list[str]:
    """Build the sampled-token OPD command (``verl==0.8.0``, k1 policy gradient)."""
    cfg = PROTOCOL_2 if protocol == "protocol_2" else PROTOCOL_1
    cmd = [
        python_bin,
        "-m",
        "verl.trainer.main_ppo",
        f"actor_rollout_ref.model.path={student_model}",
        f"distillation.teacher_models.teacher_model.model_path={teacher_model}",
        f"data.train_files={train_parquet}",
        f"data.train_batch_size={cfg.prompt_batch_size}",
        "data.shuffle=false",
        "data.apply_chat_template_kwargs.enable_thinking=false",
        f"data.max_prompt_length={cfg.max_prompt_length}",
        f"data.max_response_length={cfg.max_response_length}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={cfg.ppo_mini_batch_size}",
        f"actor_rollout_ref.actor.optim.lr={cfg.learning_rate}",
        f"actor_rollout_ref.rollout.n={cfg.rollouts_per_prompt}",
        "actor_rollout_ref.actor.use_kl_loss=false",
        "algorithm.use_kl_in_reward=false",
        "distillation.enabled=true",
        "distillation.distillation_loss.loss_mode=k1",
        "distillation.distillation_loss.use_policy_gradient=true",
        "distillation.distillation_loss.use_task_rewards=false",
        "distillation.distillation_loss.distillation_loss_coef=1.0",
        f"trainer.total_epochs={cfg.epochs}",
        f"trainer.save_freq={cfg.save_freq_steps}",
        f"trainer.n_gpus_per_node={n_gpus}",
        f"trainer.default_local_dir={output_dir}",
        f"actor_rollout_ref.rollout.seed={seed}",
    ]
    if protocol == "protocol_2":
        cmd.append(f"+posttrain_arithmetic.opd_signal_mode={signal_mode}")
    return cmd
