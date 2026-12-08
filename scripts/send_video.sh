#!/usr/bin/env bash
# Отправка видео в проект ОДНОЙ командой:
#
#   ./scripts/send_video.sh ~/Downloads/gta6.mp4
#
# Что делает:
#   1. сжимает видео до 720p/540p (для нарезки этого достаточно);
#   2. режет на части по 24 МБ (лимит загрузки через сайт GitHub);
#   3. если установлен gh и ты залогинен — сам создаёт репозиторий и заливает;
#      иначе просто открывает папку и печатает ОДНУ ссылку для перетаскивания файлов.
#
# Ключи:
#   --fast            сильнее сжать (меньше частей, чуть мягче картинка)
#   --repo ИМЯ        имя репозитория (по умолчанию gta6-raw)
#   --dry             ничего не заливать, только подготовить файлы
#   -h, --help        эта справка
set -euo pipefail

SRC=""
REPO="gta6-raw"
FAST=0
DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --fast) FAST=1 ;;
    --dry) DRY=1 ;;
    -h|--help)
      sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    --repo) REPO="${2:?--repo требует имя}"; shift ;;
    -*) echo "неизвестный ключ: $1"; exit 1 ;;
    *) SRC="$1" ;;
  esac
  shift
done

[ -n "$SRC" ] || { echo "использование: ./scripts/send_video.sh путь/к/видео.mp4 [--fast] [--repo имя]"; exit 1; }
[ -f "$SRC" ] || { echo "✗ нет файла: $SRC"; exit 1; }

WORK="send_$(basename "${SRC%.*}")"
LIMIT_MB=24          # лимит сайта GitHub при перетаскивании файлов

FFMPEG="$(command -v ffmpeg || true)"
[ -z "$FFMPEG" ] && FFMPEG="$(python3 -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())" 2>/dev/null || true)"

mkdir -p "$WORK"

# ---- выбор качества: длинные видео сжимаем сильнее, чтобы было меньше частей
DURATION=$("$FFMPEG" -hide_banner -i "$SRC" 2>&1 | grep -oE "Duration: [0-9:.]+" | head -1 | cut -d' ' -f2 || true)
SECS=$(python3 - "$DURATION" <<'PY' 2>/dev/null || echo 0
import sys
d = sys.argv[1] if len(sys.argv) > 1 else ""
p = d.split(":")
try:
    h, m, s = int(p[0]), int(p[1]), float(p[2])
    print(int(h * 3600 + m * 60 + s))
except Exception:
    print(0)
PY
)
HEIGHT=720
[ "$SECS" -gt 1800 ] && HEIGHT=540
[ "$FAST" -eq 1 ] && HEIGHT=540
CRF=29
[ "$FAST" -eq 1 ] && CRF=32

SIZE_MB=$(( $(wc -c < "$SRC") / 1024 / 1024 ))
if [ "$SIZE_MB" -le "$LIMIT_MB" ]; then
  echo "• файл маленький ($SIZE_MB МБ) — беру как есть"
  cp "$SRC" "$WORK/source.mp4"
else
  [ -n "$FFMPEG" ] || { echo "✗ нужен ffmpeg: brew install ffmpeg  ||  sudo apt install ffmpeg"; exit 1; }
  echo "▶ сжимаю до ${HEIGHT}p (это займёт несколько минут)…"
  "$FFMPEG" -y -hide_banner -loglevel warning -i "$SRC" \
    -vf "scale=-2:${HEIGHT},format=yuv420p" -c:v libx264 -preset veryfast -crf "$CRF" \
    -c:a aac -b:a 64k -ac 1 -movflags +faststart "$WORK/source.mp4"
fi
echo "✓ файл готов: $(du -h "$WORK/source.mp4" | cut -f1)"

# ---- нарезка
NEW_MB=$(( $(wc -c < "$WORK/source.mp4") / 1024 / 1024 ))
( cd "$WORK"
  rm -f part_*
  if [ "$NEW_MB" -gt "$LIMIT_MB" ]; then
    echo "▶ режу на части по ${LIMIT_MB} МБ…"
    split -b "${LIMIT_MB}M" source.mp4 part_
    echo "  частей: $(ls -1 part_* | wc -l | tr -d ' ')"
    rm -f source.mp4   # чтобы не заливать видео дважды: части соберут его обратно
  else
    echo "• влезает одним файлом"
    cp source.mp4 part_00
  fi
)

# ---- заливка
cd "$WORK"
[ -d .git ] || git init -q
git add -A >/dev/null
git -c user.name="video upload" -c user.email="video@local" commit -qm "raw video" 2>/dev/null || true

if [ "$DRY" -eq 0 ] && command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
  LOGIN=$(gh api user --jq .login 2>/dev/null || echo "")
  if [ -n "$LOGIN" ] && gh repo create "$REPO" --public --source=. --push >/dev/null 2>&1; then
    echo
    echo "✅ ГОТОВО. Напиши в чат:  готово, $LOGIN/$REPO"
    exit 0
  fi
fi

# ---- ручной путь: всё уже подготовлено, осталось перетащить файлы
LOGIN=$(gh api user --jq .login 2>/dev/null || echo "ТВОЙ-ЛОГИН")
echo
echo "Остался один шаг — перетащить файлы в браузере:"
echo
echo "  1) открой:  https://github.com/new?name=$REPO"
echo "     (Public → Create repository)"
echo "  2) в новом репозитории: Add file → Upload files"
echo "  3) перетащи ТУДА ВСЁ содержимое папки:"
echo "     $PWD"
echo "     (файлы part_* — можно все сразу)"
echo "  4) нажми Commit changes и напиши в чат:  готово, $LOGIN/$REPO"
echo
echo "Файлы уже лежат в папке, ничего больше делать не нужно."
