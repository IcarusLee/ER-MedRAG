#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python="./.venv/bin/python"

if ! "$python" -c 'import importlib.util, sys; raise SystemExit(sys.version_info[:2] != (3, 12) or importlib.util.find_spec("mlx_lm") is None)' >/dev/null 2>&1; then
    if ! command -v uv >/dev/null 2>&1; then
        printf '%s\n' '首次配置环境需要 uv。请先安装 uv，再运行 bash start.sh。' >&2
        exit 1
    fi
    uv sync --locked --python 3.12
fi

if [[ ! -f artifacts/index.sqlite3 ]]; then
    "$python" -m er_medrag prepare
fi

# Resolve the pinned base model once before switching the server to offline mode.
"$python" -c 'from er_medrag.training import model_path; model_path()'
export HF_HUB_OFFLINE=1
exec "$python" -m er_medrag serve --port 8000
