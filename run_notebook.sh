#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi

. .venv/bin/activate

python -m pip install -r requirements.txt

mkdir -p pages output reports .cache/jupyter/runtime .cache/jupyter/data .cache/jupyter/config .cache/matplotlib

export JUPYTER_RUNTIME_DIR="$PWD/.cache/jupyter/runtime"
export JUPYTER_DATA_DIR="$PWD/.cache/jupyter/data"
export JUPYTER_CONFIG_DIR="$PWD/.cache/jupyter/config"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"

python -m notebook DocumentRenamer.ipynb \
  --no-browser \
  --ip 127.0.0.1 \
  --port 8888 \
  --IdentityProvider.token=''
