#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE=1

python - <<'PY'
import os
import platform
import sys

if (sys.platform, platform.machine(), sys.version_info[:2]) != ("linux", "x86_64", (3, 11)):
    raise SystemExit("请在 Linux x86_64 GPU 节点上使用 Python 3.11。")
if sys.prefix == sys.base_prefix and os.getenv("CONDA_DEFAULT_ENV", "base") == "base":
    raise SystemExit("请先激活独立的 conda 或 venv 环境。")
PY

python -m pip install --upgrade 'pip==25.2' 'setuptools==79.0.1' 'wheel==0.45.1'
# The PyPI Linux x86_64 Torch 2.8 wheels ship the CUDA 12.8 runtime.
python -m pip install \
    'torch==2.8.0' 'torchvision==0.23.0' 'torchaudio==2.8.0' \
    'verl[vllm]==0.6.1' 'vllm==0.11.0' 'ray[default]==2.49.2' \
    'tensordict==0.10.0' 'torchdata==0.11.0' 'hydra-core==1.3.2' \
    'transformers==4.56.2' 'peft==0.17.1' 'accelerate==1.10.1' \
    'datasets==4.1.1' 'pyarrow==21.0.0' 'pandas==2.3.2' 'numpy==1.26.4' \
    'opencv-python-headless==4.11.0.86' 'matplotlib==3.10.6' \
    'openai==1.109.1' 'fastapi==0.116.1' 'pydantic==2.11.9'

abi="$(python - <<'PY'
import torch

if not torch.cuda.is_available() or torch.version.cuda != "12.8":
    raise SystemExit(f"检查 nvidia-smi 和 CUDA_VISIBLE_DEVICES，需要 CUDA 12.8 版 PyTorch，当前为 {torch.__version__}。")
print(str(torch.compiled_with_cxx11_abi()).upper())
PY
)"

if [[ "${FLASH_ATTN_FORCE_BUILD:-}" == TRUE ]]; then
    # Source fallback for hosts with a local CUDA 12.8 toolkit.
    export MAX_JOBS="${MAX_JOBS:-4}" FLASH_ATTN_CUDA_ARCHS="${FLASH_ATTN_CUDA_ARCHS:-120}"
    python -m pip install --no-build-isolation --no-deps --no-cache-dir --force-reinstall 'flash-attn==2.8.3'
else
    base=https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3
    wheel="flash_attn-2.8.3+cu12torch2.8cxx11abi${abi}-cp311-cp311-linux_x86_64.whl"
    if [[ "$abi" == TRUE ]]; then
        sha=3d41b2fc55753faa7f45d6568ea73a96b96afb48b82994ab9b49bcbcb6c87588
    else
        sha=f1a9e6cb4dfbd1647e56235d81fd6b56e6cd01c7ea3249968ca4aa36c389371a
    fi
    python -m pip install --no-deps "${FLASH_ATTN_WHEEL:-$base/$wheel#sha256=$sha}"
fi
python -m pip check

python - <<'PY'
from importlib.metadata import version

import torch
from flash_attn import flash_attn_func
from torch.distributed.fsdp import fully_shard
from transformers import Qwen3ForCausalLM
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer

qkv = [torch.randn(1, 16, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
flash_attn_func(*qkv, causal=True).float().mean().backward()
torch.cuda.synchronize()
print(torch.cuda.get_device_name(), "CUDA", torch.version.cuda, "GPUs", torch.cuda.device_count())
for package in ("torch", "verl", "vllm", "ray", "flash-attn", "transformers", "peft"):
    print(package, version(package))
PY
