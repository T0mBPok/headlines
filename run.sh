#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi

. .venv/bin/activate

python -m pip install -r requirements.txt

mkdir -p pages output reports

if ! find pages -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.tif' -o -iname '*.tiff' -o -iname '*.bmp' \) | grep -q .; then
  echo "Положи изображения в папку pages/ и запусти ./run.sh еще раз."
  exit 0
fi

python -m document_renamer verify-folder pages \
  --dictionary data/titles.csv \
  --lang rus+eng \
  --session reports/verification_session.json \
  --host 127.0.0.1 \
  --port 8787
