#!/bin/bash
# Цикл дообучения unet_rcnn: export -> build set -> fine-tune на kiisd-gpu -> gate -> (если принят) версия на стенд.
# Запуск на box из корня репозитория:  ml_common/unet_rcnn/finetune/cycle.sh RUN_NAME [MINUTES]
# Требует: MGTS_DATA (каталог с исходными CSV), FT_ROOT (рабочий каталог), STAND_API (клиент выгрузки отметок),
#          CURRENT_PT (текущие веса), GPU_HOST (ssh-алиас). На GPU уходят только код и npz, без секретов.
set -euo pipefail
RUN=$1; MIN=${2:-20}
: "${MGTS_DATA:=/workspace/mgts/MGTS_data}" "${FT_ROOT:=/workspace/unet/ft}" "${GPU_HOST:=kiisd-gpu}"
: "${PY:=/workspace/plan_work/venv_A/bin/python}" "${CURRENT_PT:=$FT_ROOT/store/current/unet_rcnn.pt}"
: "${STAND_API:=$FT_ROOT/stand_api.py}" "${EXTRA_DATA:=}"
W=$FT_ROOT/runs/$RUN; mkdir -p "$W"
echo "== 1. export отметок операторов и флагов source (стенд)"
if [ -n "${SKIP_EXPORT:-}" ]; then echo '{"marks":[],"record_sources":[]}' > "$W/export.json"
else python3 "$STAND_API" "/api/v2/training/marks/export?model=${FT_MODEL:-unet_rcnn}" > "$W/export.json"; fi
echo "== 2. сборка набора по белому списку"
ARGS=(--data "$MGTS_DATA"); [ -n "$EXTRA_DATA" ] && ARGS+=(--data "$EXTRA_DATA")
# FT_TRAIN_AUTHORS — псевдонимы авторов, чьи отметки можно учить (через пробел). Пусто → все отметки только eval.
# Аналитики МГТС (mgts*) в train не попадают никогда; FT_HOLDOUT_RECORDS — sha256 записей фолда LORO.
for x in ${FT_TRAIN_AUTHORS:-}; do ARGS+=(--train-author "$x"); done
for x in ${FT_HOLDOUT_RECORDS:-}; do ARGS+=(--holdout-record "$x"); done
# FT_EVAL_ONLY_ALIASES — файл денайлиста из БД (псевдонимы/пары project,user_id аналитиков МГТС); обязателен при FT_TRAIN_AUTHORS.
[ -n "${FT_EVAL_ONLY_ALIASES:-}" ] && ARGS+=(--eval-only-aliases "$FT_EVAL_ONLY_ALIASES")
for x in ${FT_PROJECT:-}; do ARGS+=(--project "$x"); done
$PY -m ml_common.unet_rcnn.finetune.build_set "${ARGS[@]}" --marks "$W/export.json" --cache "$FT_ROOT/cache_sha" --out "$W/set" --model "${FT_MODEL:-unet_rcnn}" | tee "$W/build_set.log"
echo "== 3. на $GPU_HOST: только код и npz"
R=dts_train/ft/$RUN
ssh "$GPU_HOST" "mkdir -p $R/code/ml_common $R/init"
# только исходники (*.py, *.sh, whitelist.json) и npz набора; секреты и CSV не копируются
tar -c ml_common/__init__.py $(find ml_common/unet_rcnn \( -name '*.py' -o -name '*.sh' -o -name '*.json' \) -not -path '*__pycache__*') | ssh "$GPU_HOST" "tar -x -C $R/code"
# npz кэшируются на GPU по sha (имя = первые 16 знаков sha256 исходного CSV): грузим только недостающие
ssh "$GPU_HOST" "mkdir -p dts_train/ft/cache_sha $R/set"
HAVE=$(ssh "$GPU_HOST" "ls dts_train/ft/cache_sha")
NEED=(); for f in "$W"/set/*.npz; do n=$(basename "$f"); grep -qx "$n" <<<"$HAVE" || NEED+=("$n"); done
[ ${#NEED[@]} -gt 0 ] && tar -chC "$W/set" "${NEED[@]}" | ssh "$GPU_HOST" "tar -x -C dts_train/ft/cache_sha"
tar -cC "$W/set" set_manifest.json marks.json | ssh "$GPU_HOST" "tar -x -C $R/set"
NAMES=$(cd "$W/set" && ls *.npz | tr '\n' ' ')  # только записи этого набора (белый список)
ssh "$GPU_HOST" "cd $R/set && for n in $NAMES; do ln -sf \$HOME/dts_train/ft/cache_sha/\$n .; done"
ssh "$GPU_HOST" "cat > $R/init/unet_rcnn.pt" < "$CURRENT_PT"
# --allow-no-marks только при ALLOW_NO_MARKS=1; иначе gate без отметок печатает REJECTED
MARKS_ARG=""
if [ "${ALLOW_NO_MARKS:-}" = "1" ]; then MARKS_ARG="--allow-no-marks"; fi
ssh "$GPU_HOST" "cd $R && nohup bash code/ml_common/unet_rcnn/finetune/gpu_run.sh \$HOME/$R $MIN $MARKS_ARG > run.out 2>&1 < /dev/null &"
echo "   ждём (лог: ssh $GPU_HOST tail ~/$R/train.out)"
until ssh "$GPU_HOST" "grep -qE 'DONE|FAILED' $R/status 2>/dev/null"; do sleep 60; done
echo "== 4. забираем кандидата и отчёт gate"
mkdir -p "$W/cand"; ssh "$GPU_HOST" "tar -cC $R cand status gate.out temp.max train.out" | tar -x -C "$W"
cat "$W/gate.out"; echo "max GPU temp: $(cat "$W/temp.max") C"
$PY -m ml_common.unet_rcnn.finetune.versions add "$FT_ROOT/store" "$W/cand" > "$W/version"
if grep -q '^ACCEPTED' "$W/gate.out"; then
  echo "== 5. принят: версия $(head -1 "$W/version") -> current (previous сохраняется для отката)"
  $PY -m ml_common.unet_rcnn.finetune.versions promote "$FT_ROOT/store" "$(head -1 "$W/version")"
  [ -n "${STAGE_CMD:-}" ] && $STAGE_CMD "$FT_ROOT/store/current"
else
  echo "== 5. отклонён: current не меняется ($(readlink "$FT_ROOT/store/current"))"
fi
