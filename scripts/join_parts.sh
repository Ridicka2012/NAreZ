#!/usr/bin/env bash
# Склеивает части, сделанные prepare_upload.sh (или `split -b ...`), обратно в один файл.
#   ./scripts/join_parts.sh upload_gta6 out.mp4
set -euo pipefail

DIR="${1:?укажи папку с частями: ./scripts/join_parts.sh upload_gta6 [out.mp4]}"
OUT="${2:-joined_$(basename "$DIR").mp4}"

shopt -s nullglob
PARTS=("$DIR"/part_*)
[ ${#PARTS[@]} -gt 0 ] || { echo "в $DIR нет файлов part_*"; exit 1; }

cat "${PARTS[@]}" > "$OUT"
echo "✓ склеено: $OUT ($(du -m "$OUT" | cut -f1) МБ) из ${#PARTS[@]} частей"
