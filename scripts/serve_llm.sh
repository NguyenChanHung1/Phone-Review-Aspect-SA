#!/usr/bin/env bash
# Serve a model for the llm-prompting method: vLLM with an OpenAI-compatible API.
#
# Usage:
#   scripts/serve_llm.sh                       # Qwen/Qwen3-14B-AWQ on port 8000
#   scripts/serve_llm.sh Qwen/Qwen3-8B-AWQ     # another model
#
# vLLM is not a dependency of this repository: install it in its own
# environment and point VLLM at it. Settings, from the environment or from
# .env at the repository root:
#
#   VLLM=/path/to/venv/bin/vllm   default: vllm on PATH
#   PORT=8000                     must match LLM_BASE_URL
#   MAX_MODEL_LEN=4096            longest prompt plus answer, in tokens
#   GPU_UTIL=0.90                 share of GPU memory vLLM may take
#   HF_HOME, HF_HUB_OFFLINE=1     Hugging Face cache, and no download
#
# The server listens on 127.0.0.1 only and asks for no API key. Before
# exposing it to other machines, add --api-key. One 14B model fills a 16 GB
# GPU; stop the server (Ctrl-C) before serving another model.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# Read KEY=VALUE lines of .env; a variable already set in the environment wins.
if [[ -f "$ROOT/.env" ]]; then
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line#export }"
        [[ "$line" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
        key="${BASH_REMATCH[1]}"
        value="${BASH_REMATCH[2]%%[[:space:]]#*}"       # drop a trailing comment
        value="${value%"${value##*[![:space:]]}"}"       # and trailing spaces
        value="${value#[\"\']}"
        value="${value%[\"\']}"
        [[ -z "${!key:-}" ]] && export "$key=$value"
    done < "$ROOT/.env"
fi

MODEL="${1:-Qwen/Qwen3-14B-AWQ}"
VLLM="${VLLM:-vllm}"
if ! command -v "$VLLM" > /dev/null; then
    echo "error: vLLM not found at '$VLLM'; install it, or set VLLM in .env" >&2
    exit 1
fi

# --served-model-name: answer to the Hugging Face id, which results record.
# --generation-config vllm: ignore the model's default sampling settings, so
#   only what the method sends (greedy) applies.
exec "$VLLM" serve "$MODEL" \
    --served-model-name "$MODEL" \
    --host 127.0.0.1 \
    --port "${PORT:-8000}" \
    --max-model-len "${MAX_MODEL_LEN:-4096}" \
    --gpu-memory-utilization "${GPU_UTIL:-0.90}" \
    --generation-config vllm
