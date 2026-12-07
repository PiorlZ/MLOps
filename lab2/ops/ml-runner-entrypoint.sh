#!/bin/sh
# Запуск uvicorn не от root. Потоки BLAS/OpenMP берутся из окружения (compose или docker run).
set -eu

if [ "$(id -u)" -eq 0 ]; then
  echo "ml-runner: отказ стартовать от root" >&2
  exit 1
fi

PORT="${APP_PORT:-8082}"
MODULE="${DTS_APP_MODULE:-ml_common.service.app:app}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-$OMP_NUM_THREADS}"
export OMP_DYNAMIC="${OMP_DYNAMIC:-FALSE}"
export MKL_DYNAMIC="${MKL_DYNAMIC:-FALSE}"
export PYTHONPATH="${PYTHONPATH:-/app}"
export PYTHONDONTWRITEBYTECODE=1

cd /app
exec uvicorn "$MODULE" --host 0.0.0.0 --port "$PORT" --workers 1
