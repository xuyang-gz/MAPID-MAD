set -e
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ -z "${OPENAI_API_KEY:-}" ] && [ -z "${DEEPSEEK_API_KEY:-}" ]; then
  echo "Please set OPENAI_API_KEY or DEEPSEEK_API_KEY before running this script."
  exit 1
fi

python3 "$SCRIPT_DIR/code/debate4tran.py"
