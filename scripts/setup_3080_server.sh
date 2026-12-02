#!/usr/bin/env bash
set -Eeuo pipefail

ENV_PREFIX="${METADRIVE_ENV_PREFIX:-$HOME/.local/share/metadrive/envs/metadrive-cuda}"
PROJECT_ROOT="${METADRIVE_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/.local/share/micromamba}"
MICROMAMBA="$HOME/.local/bin/micromamba"
MANAGER=""
MANAGER_KIND=""

log() {
  printf '[metadrive-setup] %s\n' "$*"
}

die() {
  printf '[metadrive-setup] ERROR: %s\n' "$*" >&2
  exit 1
}

command -v nvidia-smi >/dev/null 2>&1 || die "未找到 nvidia-smi，请先由管理员安装 NVIDIA 驱动。"
[[ -f "$PROJECT_ROOT/setup.py" ]] || die "PROJECT_ROOT 不是 MetaDrive 仓库：$PROJECT_ROOT"

log "项目目录：$PROJECT_ROOT"
log "环境目录：$ENV_PREFIX"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

if command -v micromamba >/dev/null 2>&1; then
  MANAGER="$(command -v micromamba)"
  MANAGER_KIND="micromamba"
elif command -v mamba >/dev/null 2>&1; then
  MANAGER="$(command -v mamba)"
  MANAGER_KIND="mamba"
elif command -v conda >/dev/null 2>&1; then
  MANAGER="$(command -v conda)"
  MANAGER_KIND="conda"
elif [[ ! -x "$MICROMAMBA" ]]; then
  log "未找到 Conda/Mamba，安装用户级 micromamba。"
  command -v curl >/dev/null 2>&1 || die "未找到 curl。"
  mkdir -p "$(dirname "$MICROMAMBA")"
  tmp_dir="$(mktemp -d)"
  trap 'rm -rf "$tmp_dir"' EXIT
  curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest \
    | tar -xj -C "$tmp_dir" bin/micromamba
  install -m 0755 "$tmp_dir/bin/micromamba" "$MICROMAMBA"
fi

if [[ -z "$MANAGER" ]]; then
  MANAGER="$MICROMAMBA"
  MANAGER_KIND="micromamba"
fi

export MAMBA_ROOT_PREFIX
log "环境管理器：$MANAGER_KIND ($MANAGER)"

packages=(
  "python=3.11"
  pip
  "pytorch=2.5.1"
  "torchvision=0.20.1"
  "pytorch-cuda=12.1"
  ffmpeg
  "numpy<2"
  pandas
  scipy
  scikit-learn
  matplotlib
  seaborn
)

if [[ -x "$ENV_PREFIX/bin/python" ]]; then
  log "环境已存在，更新依赖。"
  "$MANAGER" install -y -p "$ENV_PREFIX" \
    -c pytorch -c nvidia -c conda-forge "${packages[@]}"
else
  log "创建 CUDA 12.1 + SUMO 环境。"
  "$MANAGER" create -y -p "$ENV_PREFIX" \
    -c pytorch -c nvidia -c conda-forge "${packages[@]}"
fi

log "安装当前仓库及实验依赖。"
"$MANAGER" run -p "$ENV_PREFIX" python -m pip install --upgrade pip setuptools wheel
"$MANAGER" run -p "$ENV_PREFIX" python -m pip install -e "${PROJECT_ROOT}[cuda]"
"$MANAGER" run -p "$ENV_PREFIX" python -m pip install "eclipse-sumo==1.20.0" wandb pytest

SUMO_HOME="$("$MANAGER" run -p "$ENV_PREFIX" python -c 'from pathlib import Path; import sumolib; print(Path(sumolib.__file__).resolve().parents[2])')"
[[ -d "$SUMO_HOME/tools" && -x "$SUMO_HOME/bin/sumo" ]] \
  || die "Eclipse SUMO 已安装，但未找到预期的 tools/ 或 bin/sumo。"

activate_dir="$ENV_PREFIX/etc/conda/activate.d"
deactivate_dir="$ENV_PREFIX/etc/conda/deactivate.d"
mkdir -p "$activate_dir" "$deactivate_dir"

cat >"$activate_dir/metadrive.sh" <<EOF
export METADRIVE_PROJECT_ROOT="$PROJECT_ROOT"
export SUMO_HOME="$SUMO_HOME"
export _METADRIVE_OLD_PYTHONPATH="\${PYTHONPATH-}"
export _METADRIVE_OLD_PATH="\${PATH-}"
export PATH="$SUMO_HOME/bin:\$PATH"
export PYTHONPATH="$PROJECT_ROOT:$SUMO_HOME/tools\${PYTHONPATH:+:\$PYTHONPATH}"
EOF

cat >"$deactivate_dir/metadrive.sh" <<'EOF'
export PYTHONPATH="${_METADRIVE_OLD_PYTHONPATH-}"
export PATH="${_METADRIVE_OLD_PATH-}"
unset _METADRIVE_OLD_PYTHONPATH
unset _METADRIVE_OLD_PATH
unset METADRIVE_PROJECT_ROOT
unset SUMO_HOME
EOF

log "验证 CUDA、SUMO 和 MetaDrive。"
SUMO_HOME="$SUMO_HOME" PATH="$SUMO_HOME/bin:$PATH" PYTHONPATH="$PROJECT_ROOT:$SUMO_HOME/tools" \
  "$MANAGER" run -p "$ENV_PREFIX" python - <<'PY'
import os
import subprocess

import sumolib
import torch
import metadrive

assert torch.cuda.is_available(), "PyTorch 未识别到 CUDA；请检查 NVIDIA 驱动版本。"
x = torch.randn(1024, 1024, device="cuda")
y = x @ x
torch.cuda.synchronize()

print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
print("SUMO_HOME:", os.environ["SUMO_HOME"])
print("sumolib:", sumolib.__file__)
print("MetaDrive:", metadrive.__file__)
print(subprocess.check_output(["sumo", "--version"], text=True).splitlines()[0])
print("CUDA matrix check:", tuple(y.shape))
PY

cat <<EOF

安装完成。

不激活直接运行：
  "$MANAGER" run -p "$ENV_PREFIX" python meta_dreamer_pytorch/main.py --help

使用已有 Conda/Mamba 时，也可按服务器原有方式激活：
  $MANAGER_KIND activate "$ENV_PREFIX"

环境位置：$ENV_PREFIX
SUMO_HOME：$SUMO_HOME
EOF
