# Runtime environment defaults, sourced by scripts/lib/common.sh.
# Override any of these from the environment instead of editing, e.g.
#   BASE_MODEL=/path/to/Qwen3-8B bash scripts/train.sh --dataset cd --setting real_retrieved
# Defaults assume the two python envs live under the repo root; export MAS_PY / RECBOLE_PY to override.

AGENTR_ROOT=${AGENTR_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export AGENTR_ROOT

# Python envs (see README "Environments"):
#   MAS_PY     vLLM + transformers + peft   (rollout, SFT, eval, prompt/SFT data building)
#   RECBOLE_PY RecBole 1.2.1                (SASRec training, recall / hard-negative export)
export MAS_PY=${MAS_PY:-$AGENTR_ROOT/.venv_mas/bin/python}
export RECBOLE_PY=${RECBOLE_PY:-$AGENTR_ROOT/.venv_recbole/bin/python}

# Base LLM (Qwen3-8B, HF format). Rollout, SFT init and the zero-shot prompt baseline use it.
export BASE_MODEL=${BASE_MODEL:-$AGENTR_ROOT/models/Qwen/Qwen3-8B}

# CUDA toolkit bin (nvcc/ninja for vLLM / FlashInfer JIT).
export CUDA_BIN=${CUDA_BIN:-/usr/local/cuda-12.9/bin}

# Multi-node SFT (scripts/lib/lora_sft.sh): NCCL interface PREFIX, not a full NIC name
# (NIC names can differ across nodes, e.g. enp72s0 vs enp73s0).
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-enp}
