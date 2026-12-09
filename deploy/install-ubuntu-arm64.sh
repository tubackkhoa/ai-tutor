#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

sudo apt-get update
sudo apt-get install -y \
  ffmpeg \
  libsndfile1 \
  libopenblas0 \
  python3 \
  python3-pip \
  python3-venv

python3 -m venv "${project_root}/.venv"
"${project_root}/.venv/bin/python" -m pip install --upgrade pip
"${project_root}/.venv/bin/pip" install -r "${project_root}/requirements.txt"
"${project_root}/.venv/bin/python" "${project_root}/scripts/setup_edge_models.py"

if [[ ! -f "${project_root}/.env" ]]; then
  cp "${project_root}/.env.example" "${project_root}/.env"
  echo "Created ${project_root}/.env. Add the remote LLM/Vision API key."
fi

cat <<EOF
Installation complete.

Start the backend:
  cd ${project_root}
  .venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000

Open:
  http://127.0.0.1:8000
EOF
