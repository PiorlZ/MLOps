#!/bin/bash
# Запуск дообучения + gate на GPU-машине под температурным сторожем.
# gpu_run.sh RUN_DIR MINUTES   (RUN_DIR содержит code/, set/, init/unet_rcnn.pt)
# Политика: >=83 °C — троттлинг (пауза процесса 30 с); >=87 °C или >83 °C дольше 10 мин — kill.
# Чужие процессы (gpu_monitor и т. п.) не трогаем: сигналы только своему PID.
set -u
RUN=$1; MIN=${2:-20}
SMI=${SMI:-/usr/lib/wsl/lib/nvidia-smi}; [ -x "$SMI" ] || SMI=nvidia-smi
PY=${PY:-$HOME/dts_train/venv/bin/python}
cd "$RUN/code" || exit 1
temp() { "$SMI" --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1; }
watch() {  # $1 = pid
  local hot_since=0 max=0 t now
  while kill -0 "$1" 2>/dev/null; do
    t=$(temp); t=${t:-0}; now=$(date +%s); [ "$t" -gt "$max" ] && max=$t
    echo "$(date +%T) $t" >> "$RUN/temp.log"; echo "$max" > "$RUN/temp.max"
    if [ "$t" -ge 87 ]; then echo "$(date +%T) KILL t=$t>=87" >> "$RUN/temp.log"; kill "$1"; return 3; fi
    if [ "$t" -gt 83 ]; then
      [ "$hot_since" -eq 0 ] && hot_since=$now
      if [ $((now - hot_since)) -ge 600 ]; then echo "$(date +%T) KILL >83 for 10 min" >> "$RUN/temp.log"; kill "$1"; return 3; fi
    else hot_since=0; fi
    if [ "$t" -ge 83 ]; then
      echo "$(date +%T) THROTTLE t=$t" >> "$RUN/temp.log"; kill -STOP "$1"; sleep 30; kill -CONT "$1"
    else sleep 10; fi
  done
  return 0
}
"$PY" -m ml_common.unet_rcnn.finetune.train_ft --set "$RUN/set" --init "$RUN/init/unet_rcnn.pt" --out "$RUN/cand" \
  --minutes "$MIN" --device cuda > "$RUN/train.out" 2>&1 &
P=$!; echo $P > "$RUN/train.pid"
watch $P; W=$?; wait $P; RC=$?
echo "train rc=$RC watch=$W" >> "$RUN/status"
[ "$RC" -eq 0 ] && [ "$W" -eq 0 ] || { echo FAILED >> "$RUN/status"; exit 1; }
cp "$RUN/cand/manifest.json" "$RUN/cand/manifest.train.json"
# третий аргумент — --allow-no-marks, его передаёт cycle.sh только при ALLOW_NO_MARKS=1
MARKS_ARG=${3:-}
GATE=("$PY" -m ml_common.unet_rcnn.finetune.gate --set "$RUN/set" --current "$RUN/init/unet_rcnn.pt" \
  --candidate "$RUN/cand/unet_rcnn.pt" --out "$RUN/cand/metrics.json")
[ "$MARKS_ARG" = "--allow-no-marks" ] && GATE+=(--allow-no-marks)
"${GATE[@]}" > "$RUN/gate.out" 2>&1
echo "gate rc=$?" >> "$RUN/status"; echo DONE >> "$RUN/status"
