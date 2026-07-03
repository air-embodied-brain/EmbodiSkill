#!/bin/bash
#===========================================================================
# EmbodiSkill — ALFWorld Multi-Epoch Training & Evaluation Script
#===========================================================================
#
# Usage:
#   1. Edit the "## CONFIGURATION ##" section below
#   2. Run:  bash run_epochs_alfworld.sh
#
#===========================================================================

set -euo pipefail

#--------------------------------------------------------------------
## CONFIGURATION — edit these to match your setup
#--------------------------------------------------------------------

# GPU device for the agent model (local vLLM)
GPU_DEVICE="${GPU_DEVICE:-1}"

#-------------------------------------------------------------------------
# Agent model (action generation, local vLLM)
#   Supported models: qwen2.5-7b, qwen2.5-14b, qwen2.5-32b, qwen3.5-27b
#-------------------------------------------------------------------------
AGENT_MODEL="${AGENT_MODEL:-qwen2.5-14b}"

# Agent vLLM server URL (port per model):
#   qwen2.5-7b  → http://localhost:8002/v1
#   qwen2.5-14b → http://localhost:8044/v1
#   qwen2.5-32b → http://localhost:8032/v1
#   qwen3.5-27b → http://localhost:8067/v1
AGENT_LOCAL_BASE_URL="${AGENT_LOCAL_BASE_URL:-http://localhost:8044/v1}"

#-------------------------------------------------------------------------
# Skill model (skill evolution/reflection — EmbodiSkill internals)
#   Supported backends:
#     local:  same vLLM server as agent (or a different one)
#     openai: any OpenAI-compatible API (GPT, DeepSeek, etc.)
#     gemini: Google Gemini via google-genai SDK
#-------------------------------------------------------------------------
SKILL_API_TYPE="${SKILL_API_TYPE:-openai}"          # local | openai | gemini

# Skill model name:
#   local:   qwen2.5-7b, qwen2.5-14b, qwen2.5-32b, qwen3.5-27b
#   openai:  gpt-5.2, gpt-4.1, gpt-4o, etc.
#   gemini:  gemini-3-flash-preview, gemini-2.5-pro, etc.
SKILL_MODEL="${SKILL_MODEL:-gpt-5.2}"

# Skill model server URL (only used when SKILL_API_TYPE=local):
#   Same port mapping as agent above
SKILL_LOCAL_BASE_URL="${SKILL_LOCAL_BASE_URL:-http://localhost:8044/v1}"

#-------------------------------------------------------------------------
# API keys (uncomment and set for openai / gemini backends)
#   ALTERNATIVELY: put them in ./.env and they will be auto-loaded
#-------------------------------------------------------------------------
# For openai backend:
# export OPENAI_API_KEY=""
# export OPENAI_BASE_URL="https://api.openai.com/v1"          # official
# export OPENAI_BASE_URL="https://your-proxy.com/v1"          # custom proxy

# For gemini backend:
# export GEMINI_API_KEY=""
# export GOOGLE_GEMINI_BASE_URL="https://your-gemini-proxy.com"  # optional proxy
#
# Gemini thinking control:
#   EMBODISKILL_GEMINI_DISABLE_THINKING=0  (default, thinking enabled)
#   EMBODISKILL_GEMINI_DISABLE_THINKING=1  (disable thinking for cost saving)
# export EMBODISKILL_GEMINI_DISABLE_THINKING=1
#
# Fine-grained thinking overrides (optional):
#   export EMBODISKILL_GEMINI_THINKING_BUDGET=0

#-------------------------------------------------------------------------
# Proxy settings (needed for external API access)
#   If skill model is local only, proxy is NOT needed.
#-------------------------------------------------------------------------
# Uncomment for external API access:
# export http_proxy="http://127.0.0.1:7890"
# export https_proxy="http://127.0.0.1:7890"
# export HTTP_PROXY="http://127.0.0.1:7890"
# export HTTPS_PROXY="http://127.0.0.1:7890"
# export all_proxy="http://127.0.0.1:7890"
# export ALL_PROXY="http://127.0.0.1:7890"
# export NO_PROXY="localhost,127.0.0.1"
# export no_proxy="localhost,127.0.0.1"

#-------------------------------------------------------------------------
# Training hyperparameters
#-------------------------------------------------------------------------
NUM_EPOCHS="${NUM_EPOCHS:-10}"
MAX_TRIALS="${MAX_TRIALS:-30}"
LLM_CONCURRENCY="${LLM_CONCURRENCY:-1}"
TRAIN_CHUNK_SIZE="${TRAIN_CHUNK_SIZE:-50}"
TRAIN_SHUFFLE_SEED="${TRAIN_SHUFFLE_SEED:-42}"

# Manual skill parameters
MANUAL_REFLECTION_MAX_TOKENS="${MANUAL_REFLECTION_MAX_TOKENS:-512}"
MANUAL_REVISION_MAX_TOKENS="${MANUAL_REVISION_MAX_TOKENS:-2048}"
MANUAL_SECTIONS_REFACTOR_THRESHOLD="${MANUAL_SECTIONS_REFACTOR_THRESHOLD:-100}"
EXECUTION_NOTES_REFACTOR_THRESHOLD="${EXECUTION_NOTES_REFACTOR_THRESHOLD:-50}"

#-------------------------------------------------------------------------
# Output directory (auto-generated if not set)
#-------------------------------------------------------------------------
OUTPUT_DIR="${OUTPUT_DIR:-}"

#--------------------------------------------------------------------
## INTERNALS — usually no need to edit below this line
#--------------------------------------------------------------------

export EMBODISKILL_TMPDIR="${EMBODISKILL_TMPDIR:-/tmp}"

if [ -f "./.env" ]; then
    export $(grep -v '^#' "./.env" | xargs)
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TMPDIR="${TMPDIR:-${EMBODISKILL_TMPDIR}}"
export EMBODISKILL_MAX_TOKEN="${EMBODISKILL_MAX_TOKEN:-512}"
export EMBODISKILL_MAX_INPUT_TOKENS="${EMBODISKILL_MAX_INPUT_TOKENS:-24000}"

# Build output directory name from model combo if not explicitly set
if [ -z "$OUTPUT_DIR" ]; then
    _SKILL_TAG="${SKILL_MODEL}"
    if [ "${EMBODISKILL_GEMINI_DISABLE_THINKING:-0}" = "1" ]; then
        _TASK_DIR="alfworld_think_off"
    else
        _TASK_DIR="alfworld"
    fi
    OUTPUT_DIR="${EMBODISKILL_OUTPUT_ROOT:-.db_embodiskill_epochs}/agent-${AGENT_MODEL}_skill-${_SKILL_TAG}_manual_reflection/${_TASK_DIR}/team/embodiskill"
fi
OUTPUT_ARGS=(--output_dir "${OUTPUT_DIR}")

echo "============================================"
echo "EmbodiSkill ALFWorld Training"
echo "  Agent model:  ${AGENT_MODEL} (local @ ${AGENT_LOCAL_BASE_URL})"
echo "  Skill model: ${SKILL_MODEL} (${SKILL_API_TYPE})"
echo "  GPU:          ${GPU_DEVICE}"
echo "  Epochs:       ${NUM_EPOCHS}"
echo "  Train chunk:  ${TRAIN_CHUNK_SIZE}"
echo "  Train seed:   ${TRAIN_SHUFFLE_SEED}"
echo "  Output dir:   ${OUTPUT_DIR}"
echo "============================================"

CUDA_VISIBLE_DEVICES="${GPU_DEVICE}" python3 tasks/run_epochs.py \
    --task alfworld \
    --reasoning io \
    --skill_module embodiskill \
    --max_trials "${MAX_TRIALS}" \
    --workflow team \
    --agent_model "${AGENT_MODEL}" \
    --agent_api_type local \
    --agent_local_base_url "${AGENT_LOCAL_BASE_URL}" \
    --skill_model "${SKILL_MODEL}" \
    --skill_api_type "${SKILL_API_TYPE}" \
    --skill_local_base_url "${SKILL_LOCAL_BASE_URL}" \
    --llm_concurrency "${LLM_CONCURRENCY}" \
    --successful_topk 1 \
    --manual_reflection_max_tokens "${MANUAL_REFLECTION_MAX_TOKENS}" \
    --manual_revision_max_tokens "${MANUAL_REVISION_MAX_TOKENS}" \
    --manual_sections_refactor_threshold "${MANUAL_SECTIONS_REFACTOR_THRESHOLD}" \
    --execution_notes_refactor_threshold "${EXECUTION_NOTES_REFACTOR_THRESHOLD}" \
    --num_epochs "${NUM_EPOCHS}" \
    --train_chunk_size "${TRAIN_CHUNK_SIZE}" \
    --train_shuffle_seed "${TRAIN_SHUFFLE_SEED}" \
    "${OUTPUT_ARGS[@]}"
