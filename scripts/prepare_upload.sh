#!/usr/bin/env bash
# Готовит видео к передаче: сжимает до 720p и режет на части < 100 МБ,
# чтобы файл можно было загрузить в GitHub через браузер (без git и без 40-МБ кусков).
#
# Использование:
#   ./scripts/prepare_upload.sh gta6.mp4            # части по 90 МБ
#   ./scripts/prepare_upload.sh gta6.mp4 60         # части по 60 МБ
set -euo pipefail

SRC="${1:?укажи видео: ./scripts/prepare_upload.sh video.mp4 [размер_части_МБ]}"
PART_MB="${2:-90}"
OUT_DIR="upload_$(basename "${SRC%.*}")"

# ffmpeg: системный или из python-пакета imageio-ffmpeg
FFMPEG="$(command -v ffmpeg || true)"
if [ -z "$FFMPEG" ]; then
  FFMPEG="$(python3 -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())" 2>/dev/null || true)"
fi
[ -n "$FFMPEG" ] || { echo "нет ffmpeg: установи (brew install ffmpeg / apt install ffmpeg) или pip install imageio-ffmpeg"; exit 1; }

mkdir -p "$OUT_DIR"
SMALL="$OUT_DIR/source_720p.mp4"

echo "▶ сжимаю до 720p (для анализа и нарезки этого достаточно)…"
"$FFMPEG" -y -hide_banner -loglevel warning -i "$SRC" \
  -vf "scale=-2:720" -c:v libx264 -preset veryfast -crf 28 \
  -c:a aac -b:a 96k -movflags +faststart "$SMALL"

SIZE_MB=$(du -m "$SMALL" | cut -f1 | tr -dc "0-9")
echo "✓ готово: $SMALL (${SIZE_MB} МБ)"

if [ "$SIZE_MB" -le "${SPLIT_ABOVE_MB:-95}" ]; then
  echo
  echo "Файл меньше 100 МБ — загружай его в GitHub как есть:"
  echo "  $SMALL"
  exit 0
fi

echo "▶ режу на части по ${PART_MB} МБ…"
cd "$OUT_DIR"
rm -f part_*
split -b "${PART_MB}M" source_720p.mp4 part_
ls -lh part_* | awk '{print "   ", $9, $5}'
cd ..

echo
echo "Загрузи в GitHub-репозиторий ВСЕ файлы из $OUT_DIR/ (перетащи мышкой в браузере)."
echo "Я соберу их обратно командой:  cat part_* > source_720p.mp4"
