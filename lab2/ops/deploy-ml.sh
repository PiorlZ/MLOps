#!/bin/bash
# Долгий деплой ml внутри tmux (переживает обрыв SSH).
# Вызывает fire-шаг workflow: tmux new-session -d ... "bash ops/deploy-ml.sh <sess>"
# Код выхода скрипта fire-шаг забирает из .deploy-<sess>.done (см. finish-шаг).
# Значения продублированы из env workflow (STAGING_DIR/BRANCH/PROJECT/COMPOSE_FILE/APP_PORT).
# Использование: bash ops/deploy-ml.sh deploy-ml-<run_id>
set -eu
export GIT_SSH_COMMAND="ssh -i ~/.ssh/haklolarp_deploy -o StrictHostKeyChecking=yes -o UserKnownHostsFile=~/.ssh/known_hosts"
SESS="${1:?usage: deploy-ml.sh <tmux-session>}"
DIR=/opt/haklolarp-ml
# Маркер читает обёртка tmux в каноне (echo $? > файл). Сам скрипт его не пишет.
# shellcheck disable=SC2034
DONE="$DIR/.deploy-$SESS.done"

cd "$DIR"
git fetch origin
git checkout ml
git pull --ff-only origin ml
# Веса ens_gen2. Канон (legacy fire и staged_launch) уже вызывает этот скрипт:
# токен остаётся на хосте, compose его не видит. См. docs/ops/ML_RUNNER.md.
mkdir -p "${DTS_MODELS_HOST:-/opt/haklolarp-models}"
# Каждая модель качается отдельно и НЕ валит деплой: без весов ml-runner всё равно
# поднимается (fiber и larpathon работают), а модель в /models получает available=false.
# Токен (GH_TOKEN / GITHUB_TOKEN / файл WEIGHTS_TOKEN_FILE, по умолчанию
# /opt/haklolarp-ml/.weights-token) скрипты читают сами; значение не печатается.
if [ "${DTS_SKIP_WEIGHTS_FETCH:-0}" != "1" ]; then
  bash "$DIR/scripts/fetch_weights.sh" || echo "ens_gen2 weights skipped (available=false)" >&2
  sh "$DIR/scripts/fetch_weights_fiber_nn.sh" || echo "fiber_nn weights skipped (available=false)" >&2
fi
# В образ .git не копируется. Health ждёт 40 hex в DTS_IMPLEMENTATION_SHA.
DTS_IMPLEMENTATION_SHA="$(git rev-parse HEAD)"
export DTS_IMPLEMENTATION_SHA
docker compose -p haklolarp-ml -f compose.ml.yaml up -d --build --remove-orphans
docker ps
# Холодный старт uvicorn с ML-зависимостями дольше 0 секунд — ждём по циклу.
# 8082 — api (Dockerfile.ml, без torch), 8083 — ml-runner (DTS_ML_RUNNER_PORT).
for _ in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:${APP_PORT:-8082}/health" >/dev/null \
    && curl -fsS "http://127.0.0.1:${DTS_ML_RUNNER_PORT:-8083}/health" >/dev/null; then
    break
  fi
  sleep 5
done
curl -fsS "http://127.0.0.1:${APP_PORT:-8082}/health"
echo
curl -fsS "http://127.0.0.1:${DTS_ML_RUNNER_PORT:-8083}/health"
echo
