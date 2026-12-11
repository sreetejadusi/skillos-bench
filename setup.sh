#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== RoboSkill / skillos-bench Setup (macOS Apple Silicon) ==="

# Prefer Python 3.12/3.13 via uv if system python3 lacks wheels (e.g., 3.14+),
# otherwise fall back to standard python3 -m venv.
if [ ! -d "venv" ]; then
    if command -v uv >/dev/null 2>&1; then
        echo "[1/3] Creating virtual environment with uv (Python 3.13)..."
        uv venv venv --python 3.13 --seed
    else
        echo "[1/3] Creating virtual environment with python3..."
        python3 -m venv venv
    fi
else
    echo "[1/3] Virtual environment already exists at ./venv"
fi

echo "[2/3] Installing Python dependencies (mujoco, torch, numpy, scipy, tabulate, gymnasium)..."
if command -v uv >/dev/null 2>&1; then
    uv pip install --python ./venv/bin/python --upgrade pip
    uv pip install --python ./venv/bin/python mujoco torch numpy scipy tabulate gymnasium
else
    ./venv/bin/python -m pip install --upgrade pip
    ./venv/bin/python -m pip install mujoco torch numpy scipy tabulate gymnasium
fi

echo "[3/3] Cloning google-deepmind/mujoco_menagerie into assets/mujoco_menagerie..."
mkdir -p assets
if [ -d "assets/mujoco_menagerie/.git" ]; then
    echo "mujoco_menagerie already cloned."
elif [ -d "assets/mujoco_menagerie" ]; then
    echo "assets/mujoco_menagerie exists without .git; skipping clone."
else
    if ! git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git assets/mujoco_menagerie; then
        echo "WARNING: Failed to clone mujoco_menagerie from GitHub. Environment will use clean fallback MJCF."
    fi
fi

./venv/bin/python -c "
import mujoco, torch, numpy, scipy, tabulate, gymnasium
print('mujoco:', mujoco.__version__)
print('torch:', torch.__version__, '| mps available:', torch.backends.mps.is_available())
print('numpy:', numpy.__version__)
print('scipy:', scipy.__version__)
print('gymnasium:', gymnasium.__version__)
"

echo "=== Setup complete ==="
