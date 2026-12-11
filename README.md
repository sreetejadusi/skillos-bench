# skillos-bench: MuJoCo Physics Simulation & Continual Learning Benchmark

Headless-first MuJoCo + PyTorch benchmark validating modular humanoid skill adaptation and zero-shot fleet weight transfer on the official Unitree G1 (`mujoco_menagerie/unitree_g1/g1_with_hands.xml`) on macOS (Apple Silicon).

## Architecture

- `setup.sh`: Creates `./venv`, installs `mujoco`, `torch`, `numpy`, `scipy`, `tabulate`, `gymnasium`, and clones `google-deepmind/mujoco_menagerie` into `assets/mujoco_menagerie`.
- `env/coffee_shop_env.py`: Gymnasium-compatible MuJoCo environment (`CoffeeShopEnv`) with a fixed-pelvis Unitree G1 behind a coffee counter, dynamic `freejoint` cup, static obstacles, contact force sensing, and `DomainConfig` physics randomization (`nominal`, `shifted_cafe_a`, `unseen_cafe_b`).
- `models/modular_skill.py`: `BaseSkillPolicy` (Actor-Critic PPO), `AdapterModule` (lightweight low-rank + residual adapter `<25 KB`), `PPOTrainer`, `save_adapter`, and `load_adapter`.
- `train_and_eval.py`: 4-stage quantitative validation pipeline (`N = 100+` randomized episodes per phase) plus catastrophic forgetting verification, exporting `checkpoints/cafe_a_adapter.pt` and `results/benchmark_report.json`.

## Setup & Execution

```bash
cd skillos-bench
./setup.sh
./venv/bin/python train_and_eval.py --episodes 100 --train-steps 150000
```

Optional flags:
- `--device auto|cpu|mps` (default `auto`)
- `--seed 42`
- `--episodes 100`
- `--train-steps 150000`
