#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$(pwd)"
export PDK_ROOT="$(pwd)/pdks"
exec uv run python "$@"
