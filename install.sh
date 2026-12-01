#!/usr/bin/env bash
set -euo pipefail

VENV_DIR="$HOME/venvs/llm_venv"
PROJECT_DIR="$HOME/Projects/LLMs"
MODEL="gemma4"

if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y curl python3-venv python3-pip
fi

if ! command -v ollama >/dev/null 2>&1; then
    curl -fsSL https://ollama.com/install.sh | sh
fi

for _ in $(seq 1 30); do
    curl -fsS http://localhost:11434 >/dev/null 2>&1 && break
    sleep 1
done

curl -fsS http://localhost:11434 >/dev/null

ollama pull "$MODEL"

mkdir -p "$HOME/venvs" "$PROJECT_DIR"

if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
fi

"$VENV_DIR/bin/python" -m pip install --upgrade pip
"$VENV_DIR/bin/python" -m pip install openai python-dotenv ipython jupyter ipykernel torch
"$VENV_DIR/bin/python" -m ipykernel install --user --name llm_venv --display-name "Python (llm_venv)"

if [ ! -f "$PROJECT_DIR/.env" ]; then
    cat > "$PROJECT_DIR/.env" <<'EOF'
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
GOOGLE_API_KEY=
HF_TOKEN=
EOF
    chmod 600 "$PROJECT_DIR/.env"
fi
