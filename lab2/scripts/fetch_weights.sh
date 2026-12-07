#!/bin/sh
# Идемпотентно скачать релиз весов и разложить в $DTS_MODELS_HOST/<model_key>/.
# Токен: GH_TOKEN, GITHUB_TOKEN или файл $WEIGHTS_TOKEN_FILE (по умолчанию
# /opt/haklolarp-ml/.weights-token). Значение токена не печатается.
# Локальная проверка без сети: WEIGHTS_LOCAL_TAR=/path/to.tar (рядом .sha256).
set -eu
ROOT=$(CDPATH='' cd -- "$(dirname "$0")/.." && pwd)
exec python3 "$ROOT/scripts/weights_transfer.py" fetch "$@"
