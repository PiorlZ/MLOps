#!/bin/sh
# Идемпотентно скачать веса fiber_nn (beta) и разложить в $DTS_MODELS_HOST/fiber_nn/.
# Релиз: weights-fiber_nn-acae9c2f1250, ассеты fiber_nn@acae9c2f1250.tar и .tar.sha256.
# Токен, как у fetch_weights.sh: GH_TOKEN, иначе GITHUB_TOKEN, иначе файл
# $WEIGHTS_TOKEN_FILE (по умолчанию /opt/haklolarp-ml/.weights-token). Значение не печатается.
# Качает через gh, а без gh — через GitHub API (curl, токен в 0600 header-файле, не в argv).
# Без сети: WEIGHTS_LOCAL_TAR=/path/fiber_nn@acae9c2f1250.tar (рядом .sha256).
# Отсутствие весов не ломает деплой других моделей: сервис отдаст fiber_nn available=false.
set -eu
TAG=${FIBER_NN_TAG:-weights-fiber_nn-acae9c2f1250}
ASSET=${FIBER_NN_ASSET:-fiber_nn@acae9c2f1250.tar}
WEIGHTS_SHA=acae9c2f12506ec04858c50a506b7af1ff9710c1ee56a3aaaf91edebae86a152
REPO=${WEIGHTS_REPO:-werd0y45/haklolarp}
HOST=${DTS_MODELS_HOST:-/opt/haklolarp-models}
DEST="$HOST/fiber_nn"

if [ -f "$DEST/conv1d_n2self.pt" ] && [ "$(sha256sum "$DEST/conv1d_n2self.pt" | cut -d' ' -f1)" = "$WEIGHTS_SHA" ] && [ -f "$DEST/manifest.json" ]; then
  echo "fiber_nn: already installed ($DEST)"
  exit 0
fi
mkdir -p "$HOST"
WORK=$(mktemp -d "$HOST/.fiber_nn-fetch.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
if [ -n "${WEIGHTS_LOCAL_TAR:-}" ]; then
  cp "$WEIGHTS_LOCAL_TAR" "$WORK/$ASSET"
  cp "$WEIGHTS_LOCAL_TAR.sha256" "$WORK/$ASSET.sha256"
else
  TOKEN=${GH_TOKEN:-${GITHUB_TOKEN:-}}
  TOKEN_FILE=${WEIGHTS_TOKEN_FILE:-/opt/haklolarp-ml/.weights-token}
  if [ -z "$TOKEN" ] && [ -f "$TOKEN_FILE" ]; then
    case "$(stat -c %a "$TOKEN_FILE" 2>/dev/null || echo 600)" in
      *00) ;;
      *) echo "fiber_nn: файл токена $TOKEN_FILE доступен группе или всем; нужен chmod 600" >&2 ;;
    esac
    TOKEN=$(tr -d '\r\n' < "$TOKEN_FILE")
    case "$TOKEN" in [Bb]earer\ *) TOKEN=${TOKEN#* } ;; esac
  fi
  if [ -z "$TOKEN" ]; then
    echo "fiber_nn: нет GH_TOKEN/GITHUB_TOKEN/$TOKEN_FILE; репозиторий приватный" >&2
    exit 1
  fi
  if command -v gh >/dev/null 2>&1; then
    GH_TOKEN=$TOKEN gh release download "$TAG" --repo "$REPO" --dir "$WORK" --pattern "$ASSET" --pattern "$ASSET.sha256" >/dev/null
  else
    HDR="$WORK/.auth"
    (umask 077; printf 'Authorization: Bearer %s\n' "$TOKEN" > "$HDR")
    API="https://api.github.com/repos/$REPO"
    curl -fsSL -H @"$HDR" -H "Accept: application/vnd.github+json" "$API/releases/tags/$TAG" -o "$WORK/release.json"
    for name in "$ASSET" "$ASSET.sha256"; do
      id=$(python3 -c 'import json,sys; print(next(a["id"] for a in json.load(open(sys.argv[1]))["assets"] if a["name"]==sys.argv[2]))' "$WORK/release.json" "$name")
      curl -fsSL -H @"$HDR" -H "Accept: application/octet-stream" "$API/releases/assets/$id" -o "$WORK/$name"
    done
    rm -f "$HDR"
  fi
fi
want=$(cut -d' ' -f1 "$WORK/$ASSET.sha256")
got=$(sha256sum "$WORK/$ASSET" | cut -d' ' -f1)
[ "$want" = "$got" ] || { echo "fiber_nn: tar sha256 mismatch" >&2; exit 1; }
mkdir "$WORK/x"
tar -xf "$WORK/$ASSET" -C "$WORK/x" --no-same-owner --no-same-permissions
[ "$(sha256sum "$WORK/x/fiber_nn/conv1d_n2self.pt" | cut -d' ' -f1)" = "$WEIGHTS_SHA" ] || { echo "fiber_nn: weights sha256 mismatch" >&2; exit 1; }
chmod -R a+rX "$WORK/x/fiber_nn"
rm -rf "$DEST.old"
[ -d "$DEST" ] && mv "$DEST" "$DEST.old"
mv "$WORK/x/fiber_nn" "$DEST"
rm -rf "$DEST.old"
echo "fiber_nn: installed $DEST"
