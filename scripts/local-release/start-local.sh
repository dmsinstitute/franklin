#!/bin/sh
set -eu
cd "$(dirname "$0")"
case "${1:-}" in
  --claude) export FRANKLIN_CHAT_PROVIDER=claude-code ;;
  --chatgpt)
    command -v codex >/dev/null || { echo "Install the OpenAI Codex CLI, then run codex login." >&2; exit 1; }
    codex login status || { echo "Run codex login and choose ChatGPT." >&2; exit 1; }
    export FRANKLIN_CHAT_PROVIDER=codex
    ;;
  --ollama|--lm-studio)
    [ -n "${2:-}" ] || { echo "Supply the ID of a loaded tool-capable model." >&2; exit 1; }
    if [ "$1" = "--ollama" ]; then port=11434; else port=1234; fi
    unset FRANKLIN_LLM_API_KEY
    export FRANKLIN_CHAT_PROVIDER=local FRANKLIN_LLM_URL="http://127.0.0.1:$port/v1" FRANKLIN_LLM_MODEL="$2"
    ;;
  "")
    if [ -z "${FRANKLIN_CHAT_PROVIDER:-}" ] && [ -z "${FRANKLIN_LLM_URL:-}" ] &&
       command -v claude >/dev/null; then
      export FRANKLIN_CHAT_PROVIDER=claude-code
    fi
    ;;
  *) echo "Usage: sh start-local.sh [--claude | --chatgpt | --ollama MODEL | --lm-studio MODEL]" >&2; exit 1 ;;
esac
if [ ! -x .venv/bin/python ]; then
  uv venv --python 3.12
fi
uv pip install --python .venv/bin/python -e '.[agent,cad,simulation]' 'terminado>=0.18,<0.19'
exec .venv/bin/python claude-gui.py
