"""4-Stage Scientific Validation Pipeline for RoboSkill / skillos-bench.

Executes headless MuJoCo rigid-body simulation and PyTorch PPO continual learning
across two Unitree G1 manipulation skills (skill_barista_serve, skill_counter_wipe):
  Stage 1: Base PPO training on nominal physics (>= 85% success rate)
  Stage 2: Zero-shot stress test of frozen base policy on shifted_cafe_a (N=100)
  Stage 3: Frozen-base on-site AdapterModule fine-tuning on shifted_cafe_a (N=100)
  Stage 4: Cross-fleet zero-shot transfer to Robot_B on unseen_cafe_b (N=100)
  Check  : Catastrophic forgetting re-evaluation back on nominal physics (N=100)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from tabulate import tabulate
import torch

from env.coffee_shop_env import CoffeeShopEnv
from models.modular_skill import (
    AdapterModule,
    BaseSkillPolicy,
    CriticAdapter,
    PPOConfig,
    PPOTrainer,
    evaluate_policy,
    load_adapter,
    save_adapter,
)

SKILLS = ("skill_barista_serve", "skill_counter_wipe")


def resolve_device(requested: str) -> torch.device:
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False.")
        return torch.device("mps")
    if requested == "cpu":
        return torch.device("cpu")
    # 'auto': CPU avoids MPS kernel-launch overhead on small (60->128->10) RL MLPs
    return torch.device("cpu")


def set_global_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_skill_pipeline(
    skill_name: str,
    episodes: int,
    train_steps: int,
    seed: int,
    device: torch.device,
    checkpoint_dir: Path,
) -> tuple[dict[str, Any], AdapterModule]:
    print(f"\n{'=' * 78}")
    print(f"SKILL PIPELINE: {skill_name} | N={episodes} eval episodes | max_train_steps={train_steps}")
    print(f"{'=' * 78}", flush=True)

    nom_train_env = CoffeeShopEnv(skill_name=skill_name, domain_name="nominal", seed=seed)
    nom_eval_env = CoffeeShopEnv(skill_name=skill_name, domain_name="nominal", seed=seed + 100)
    cafe_a_train_env = CoffeeShopEnv(skill_name=skill_name, domain_name="shifted_cafe_a", seed=seed + 200)
    cafe_a_eval_env = CoffeeShopEnv(skill_name=skill_name, domain_name="shifted_cafe_a", seed=seed + 300)
    cafe_b_eval_env = CoffeeShopEnv(skill_name=skill_name, domain_name="unseen_cafe_b", seed=seed + 400)

    # ------------------------------------------------------------------
    # Stage 1: Train Base Skill Policy on Nominal Physics (>= 85% SR)
    # ------------------------------------------------------------------
    print(f"\n[Stage 1] Training BaseSkillPolicy for '{skill_name}' on nominal physics...", flush=True)
    t_s1 = time.perf_counter()
    robot_a_base = BaseSkillPolicy(obs_dim=CoffeeShopEnv.OBS_DIM, act_dim=CoffeeShopEnv.ACT_DIM)
    s1_cfg = PPOConfig(
        total_steps=train_steps,
        rollout_steps=2048,
        minibatch_size=256,
        update_epochs=8,
        lr=4e-4,
        ent_coef=0.004,
        eval_every_updates=5,
        target_success_rate=0.85,
    )
    s1_train_log = PPOTrainer(robot_a_base, s1_cfg, device=device).train(
        nom_train_env,
        seed=seed,
        eval_env=nom_eval_env,
        eval_episodes=min(30, episodes),
        verbose=True,
    )
    stage1_metrics = evaluate_policy(
        nom_eval_env, robot_a_base, adapter=None, n_episodes=episodes, seed=seed + 10_000, device=device
    )
    stage1_metrics["train_steps_used"] = int(s1_train_log["total_steps"])
    stage1_metrics["convergence_steps"] = int(s1_train_log["convergence_steps"])
    stage1_metrics["wall_time_s"] = round(time.perf_counter() - t_s1, 2)

    base_ckpt_path = checkpoint_dir / f"base_{skill_name}.pt"
    torch.save(robot_a_base.state_dict(), base_ckpt_path)
    print(
        f"[Stage 1 Complete] {skill_name} Nominal SR={stage1_metrics['success_rate']*100:.1f}% | "
        f"Err={stage1_metrics['mean_pos_error_m']:.4f}m | Rew={stage1_metrics['mean_reward']:.2f} | "
        f"Tip/Spill={stage1_metrics['tip_spill_rate']*100:.1f}% | Saved -> {base_ckpt_path}",
        flush=True,
    )
    if stage1_metrics["success_rate"] < 0.85:
        print(
            f"WARNING: {skill_name} nominal SR ({stage1_metrics['success_rate']*100:.1f}%) "
            "did not reach 85% target.",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Stage 2: Stress-Test Base Skill Under Domain Shift (shifted_cafe_a)
    # ------------------------------------------------------------------
    print(f"\n[Stage 2] Stress-testing frozen base policy on shifted_cafe_a (N={episodes})...", flush=True)
    robot_a_base.freeze()
    assert not any(p.requires_grad for p in robot_a_base.parameters()), "Base policy must be frozen!"
    stage2_metrics = evaluate_policy(
        cafe_a_eval_env, robot_a_base, adapter=None, n_episodes=episodes, seed=seed + 20_000, device=device
    )
    sr_drop_pp = (stage1_metrics["success_rate"] - stage2_metrics["success_rate"]) * 100.0
    print(
        f"[Stage 2 Complete] {skill_name} Cafe A (Zero-Shot Base) SR={stage2_metrics['success_rate']*100:.1f}% "
        f"(drop: -{sr_drop_pp:.1f} pp) | Err={stage2_metrics['mean_pos_error_m']:.4f}m | "
        f"Tip/Spill={stage2_metrics['tip_spill_rate']*100:.1f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 3: On-Site Edge Adaptation (Frozen Base + AdapterModule)
    # ------------------------------------------------------------------
    print(f"\n[Stage 3] On-site edge adaptation on shifted_cafe_a (Base strictly frozen)...", flush=True)
    t_s3 = time.perf_counter()
    adapter_a = AdapterModule(obs_dim=CoffeeShopEnv.OBS_DIM, act_dim=CoffeeShopEnv.ACT_DIM)
    critic_adapter = CriticAdapter(obs_dim=CoffeeShopEnv.OBS_DIM)
    s3_cfg = PPOConfig(
        total_steps=train_steps,
        rollout_steps=2048,
        minibatch_size=256,
        update_epochs=10,
        lr=1.0e-3,
        ent_coef=0.002,
        eval_every_updates=10,
        target_success_rate=0.75,
        anchor_coef=0.03,
    )
    s3_trainer = PPOTrainer(
        robot_a_base, s3_cfg, device=device, adapter=adapter_a, critic_adapter=critic_adapter
    )
    s3_train_log = s3_trainer.train(
        cafe_a_train_env,
        seed=seed + 300,
        eval_env=cafe_a_eval_env,
        eval_episodes=min(30, episodes),
        verbose=True,
    )
    stage3_metrics = evaluate_policy(
        cafe_a_eval_env,
        robot_a_base,
        adapter=adapter_a,
        n_episodes=episodes,
        seed=seed + 20_000,
        device=device,
    )
    stage3_metrics["train_steps_used"] = int(s3_train_log["total_steps"])
    stage3_metrics["convergence_steps"] = int(s3_train_log["convergence_steps"])
    stage3_metrics["wall_time_s"] = round(time.perf_counter() - t_s3, 2)
    stage3_metrics["recovery_pp"] = round(
        (stage3_metrics["success_rate"] - stage2_metrics["success_rate"]) * 100.0, 2
    )
    stage3_metrics["episode_reward_curve"] = [round(x, 2) for x in s3_train_log["episode_rewards"]]
    stage3_metrics["episode_success_curve"] = [int(x) for x in s3_train_log["episode_successes"]]
    print(
        f"[Stage 3 Complete] {skill_name} Cafe A (Adapted) SR={stage3_metrics['success_rate']*100:.1f}% "
        f"(+{stage3_metrics['recovery_pp']:.1f} pp) | Err={stage3_metrics['mean_pos_error_m']:.4f}m | "
        f"ConvSteps={stage3_metrics['convergence_steps']}",
        flush=True,
    )

    return (
        {
            "skill_name": skill_name,
            "using_official_g1": bool(nom_train_env.using_official_g1),
            "stage1_nominal_base": stage1_metrics,
            "stage2_cafe_a_base": stage2_metrics,
            "stage3_cafe_a_adapted": stage3_metrics,
            "base_checkpoint_path": str(base_ckpt_path),
        },
        adapter_a,
    )


def run_stage4_and_forgetting(
    skill_name: str,
    base_ckpt_path: str,
    adapter_bundle_path: Path,
    episodes: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    nom_eval_env = CoffeeShopEnv(skill_name=skill_name, domain_name="nominal", seed=seed + 100)
    cafe_b_eval_env = CoffeeShopEnv(skill_name=skill_name, domain_name="unseen_cafe_b", seed=seed + 400)

    # Instantiate a completely separate Robot_B agent with frozen base weights
    robot_b_base = BaseSkillPolicy(obs_dim=CoffeeShopEnv.OBS_DIM, act_dim=CoffeeShopEnv.ACT_DIM).to(device)
    robot_b_base.load_state_dict(torch.load(base_ckpt_path, map_location=device, weights_only=True))
    robot_b_base.freeze()

    print(f"\n[Stage 4] Cross-fleet verification on unseen_cafe_b for Robot_B ({skill_name}, N={episodes})...", flush=True)
    stage4_base = evaluate_policy(
        cafe_b_eval_env, robot_b_base, adapter=None, n_episodes=episodes, seed=seed + 30_000, device=device
    )

    transferred_adapter, adapter_meta = load_adapter(
        adapter_bundle_path, skill_name=skill_name, device=device
    )
    stage4_adapted = evaluate_policy(
        cafe_b_eval_env,
        robot_b_base,
        adapter=transferred_adapter,
        n_episodes=episodes,
        seed=seed + 30_000,
        device=device,
    )
    transfer_gain_pp = (stage4_adapted["success_rate"] - stage4_base["success_rate"]) * 100.0
    print(
        f"[Stage 4 Complete] {skill_name} Cafe B: Base SR={stage4_base['success_rate']*100:.1f}% -> "
        f"With Fleet Patch SR={stage4_adapted['success_rate']*100:.1f}% (Gain: {transfer_gain_pp:+.1f} pp) | "
        f"Metadata={adapter_meta.get('source_domain', 'shifted_cafe_a')}",
        flush=True,
    )

    # Catastrophic Forgetting Check: Robot_A (with cafe_a_adapter.pt) re-evaluated on nominal
    print(f"[Forgetting Check] Re-evaluating {skill_name} + cafe_a_adapter.pt on nominal physics (N={episodes})...", flush=True)
    forgetting_nominal = evaluate_policy(
        nom_eval_env,
        robot_b_base,
        adapter=transferred_adapter,
        n_episodes=episodes,
        seed=seed + 10_000,
        device=device,
    )
    print(
        f"[Forgetting Check Complete] {skill_name} Nominal+Adapter SR={forgetting_nominal['success_rate']*100:.1f}% | "
        f"Err={forgetting_nominal['mean_pos_error_m']:.4f}m",
        flush=True,
    )
    return stage4_base, stage4_adapted, forgetting_nominal


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RoboSkill / skillos-bench: MuJoCo Physics & Continual Learning Benchmark"
    )
    parser.add_argument("--episodes", type=int, default=100, help="Evaluation episodes per phase")
    parser.add_argument("--train-steps", type=int, default=150000, help="Max PPO steps per stage")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "mps"),
        help="Torch compute device",
    )
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()

    set_global_seeds(args.seed)
    device = resolve_device(args.device)
    checkpoint_dir = Path(args.checkpoint_dir)
    output_dir = Path(args.output_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== RoboSkill / skillos-bench Quantitative Benchmark ===")
    print(
        f"Platform={platform.platform()} | MuJoCo={mujoco.__version__} | "
        f"Torch={torch.__version__} (device={device}, mps_available={torch.backends.mps.is_available()})"
    )

    t_start = time.perf_counter()
    skill_results: dict[str, Any] = {}
    adapted_modules: dict[str, AdapterModule] = {}

    for idx, skill_name in enumerate(SKILLS):
        res, adapter_mod = run_skill_pipeline(
            skill_name=skill_name,
            episodes=args.episodes,
            train_steps=args.train_steps,
            seed=args.seed + idx * 1000,
            device=device,
            checkpoint_dir=checkpoint_dir,
        )
        skill_results[skill_name] = res
        adapted_modules[skill_name] = adapter_mod

    # Export unified cafe_a_adapter.pt (<25 KB)
    adapter_path = checkpoint_dir / "cafe_a_adapter.pt"
    physics_metadata = {
        "source_domain": "shifted_cafe_a",
        "target_fleet_domain": "unseen_cafe_b",
        "skills": list(SKILLS),
        "friction_modes": [[0.20, 0.30], [0.95, 1.10]],
        "cup_mass_range_kg": [0.15, 0.65],
        "counter_z_offset_m": [-0.04, 0.04],
        "train_steps": args.train_steps,
    }
    save_adapter(adapter_path, adapted_modules, metadata=physics_metadata)
    adapter_size_bytes = os.path.getsize(adapter_path)
    adapter_size_kb = adapter_size_bytes / 1024.0
    assert adapter_size_kb < 25.0, f"Adapter exceeded 25 KB limit: {adapter_size_kb:.2f} KB"

    print(
        f"\n[Exported Fleet Patch] {adapter_path} | Size={adapter_size_kb:.2f} KB ({adapter_size_bytes} bytes)"
    )

    # Stage 4 + Catastrophic Forgetting Check using exported cafe_a_adapter.pt
    for idx, skill_name in enumerate(SKILLS):
        s4_base, s4_ad, forget_nom = run_stage4_and_forgetting(
            skill_name=skill_name,
            base_ckpt_path=skill_results[skill_name]["base_checkpoint_path"],
            adapter_bundle_path=adapter_path,
            episodes=args.episodes,
            seed=args.seed + idx * 1000,
            device=device,
        )
        skill_results[skill_name]["stage4_cafe_b_base"] = s4_base
        skill_results[skill_name]["stage4_cafe_b_adapted"] = s4_ad
        skill_results[skill_name]["forgetting_nominal_adapted"] = forget_nom

    # Build clean quantitative summary table
    table_rows = []
    for skill_name in SKILLS:
        sr = skill_results[skill_name]
        single_kb = round(adapted_modules[skill_name].payload_kb(), 2)
        phases = [
            ("1. Nominal (Base)", sr["stage1_nominal_base"], sr["stage1_nominal_base"]["convergence_steps"], 0.0),
            ("2. Cafe A (Base Zero-Shot)", sr["stage2_cafe_a_base"], "-", 0.0),
            ("3. Cafe A (Adapted)", sr["stage3_cafe_a_adapted"], sr["stage3_cafe_a_adapted"]["convergence_steps"], single_kb),
            ("4a. Unseen Cafe B (Base)", sr["stage4_cafe_b_base"], "-", 0.0),
            ("4b. Unseen Cafe B (Fleet Patch)", sr["stage4_cafe_b_adapted"], "0 (Zero-Shot)", single_kb),
            ("5. Nominal (Forgetting Check)", sr["forgetting_nominal_adapted"], "-", single_kb),
        ]
        for label, m, conv, delta_kb in phases:
            table_rows.append(
                [
                    skill_name,
                    label,
                    f"{m['success_rate'] * 100:5.1f}%",
                    f"{m['mean_pos_error_m']:.4f} m",
                    f"{m['mean_reward']:7.2f}",
                    f"{m['tip_spill_rate'] * 100:5.1f}%",
                    str(conv),
                    f"{delta_kb:.2f} KB" if isinstance(delta_kb, float) else str(delta_kb),
                ]
            )

    headers = [
        "Skill",
        "Benchmark Phase",
        "Success Rate",
        "Mean Pos Error",
        "Mean Ep Reward",
        "Tip/Spill Rate",
        "Conv Steps",
        "Adapter Delta",
    ]
    print("\n" + tabulate(table_rows, headers=headers, tablefmt="github"))
    print(
        f"\nFleet Adapter Bundle: {adapter_path} -> {adapter_size_kb:.2f} KB "
        f"({adapter_size_bytes} bytes, limit < 25.00 KB)"
    )

    report = {
        "benchmark": "skillos-bench",
        "episodes_per_phase": int(args.episodes),
        "max_train_steps": int(args.train_steps),
        "seed": int(args.seed),
        "device": str(device),
        "mps_available": bool(torch.backends.mps.is_available()),
        "mujoco_version": mujoco.__version__,
        "torch_version": torch.__version__,
        "total_wall_time_s": round(time.perf_counter() - t_start, 2),
        "fleet_adapter": {
            "path": str(adapter_path),
            "size_bytes": int(adapter_size_bytes),
            "size_kb": round(adapter_size_kb, 3),
            "per_skill_payload_kb": {
                k: round(v.payload_kb(), 3) for k, v in adapted_modules.items()
            },
            "per_skill_params": {k: int(v.num_parameters()) for k, v in adapted_modules.items()},
            "metadata": physics_metadata,
        },
        "skills": skill_results,
    }

    report_path = output_dir / "benchmark_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved quantitative benchmark report -> {report_path}")


if __name__ == "__main__":
    main()
