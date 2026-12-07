#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ -n "${PYTHON_BIN:-}" ]]; then py="$PYTHON_BIN"
elif [[ -x .venv/bin/python ]]; then py=.venv/bin/python
elif command -v python >/dev/null; then py=python
elif [[ -x "$HOME/anaconda3/bin/python" ]]; then py="$HOME/anaconda3/bin/python"
else py=python3
fi
action="${1:-tables}"
if [[ $# -gt 0 ]]; then shift; fi
case "$action" in
  train) exec "$py" -m experiments.train_models "$@" ;;
  full) exec "$py" -m experiments.full "$@" ;;
  tables) exec "$py" -m experiments.build_tables "$@" ;;
  figures) exec "$py" -m experiments.build_figures "$@" ;;
  report) "$py" -m experiments.build_tables; exec "$py" -m experiments.build_figures "$@" ;;
  main) exec "$py" -m experiments.run "$@" ;;
  verify) exec "$py" -m experiments.verify "$@" ;;
  setup) exec "$py" -m experiments.setup_baselines "$@" ;;
  *) echo "Usage: ./reproduce.sh {train|full|tables|figures|report|main|verify|setup}" >&2; exit 2 ;;
esac
