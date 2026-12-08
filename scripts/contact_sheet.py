"""Контрольный лист: по 2 кадра из каждого клипа (16:9-часть и субтитры) в одну картинку.

    python scripts/contact_sheet.py clips
"""
from __future__ import annotations

import os
import subprocess
import sys

from PIL import Image, ImageDraw

try:
    import imageio_ffmpeg

    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:  # pragma: no cover - зависит от окружения
    FFMPEG = "ffmpeg"


def grab(video: str, at: float, out: str, width: int = 300) -> bool:
    subprocess.run(
        [FFMPEG, "-y", "-v", "error", "-ss", str(at), "-i", video,
         "-frames:v", "1", "-vf", f"scale={width}:-2", out],
        check=False,
    )
    return os.path.exists(out)


def main(folder: str = "clips", at: float = 3.0) -> None:
    clips = sorted(f for f in os.listdir(folder) if f.endswith(".mp4"))
    if not clips:
        print("нет .mp4 в", folder)
        return
    thumbs = []
    tmpdir = os.path.join(folder, "frames")
    os.makedirs(tmpdir, exist_ok=True)
    for name in clips:
        path = os.path.join(folder, name)
        out = os.path.join(tmpdir, name.replace(".mp4", ".jpg"))
        if grab(path, at, out):
            thumbs.append((name, Image.open(out)))
    if not thumbs:
        print("не удалось взять кадры")
        return
    w, h = thumbs[0][1].size
    cols = min(3, len(thumbs))
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (w * cols, h * rows), "black")
    draw = ImageDraw.Draw(sheet)
    for i, (name, img) in enumerate(thumbs):
        x, y = (i % cols) * w, (i // cols) * h
        sheet.paste(img, (x, y))
        draw.text((x + 8, y + 8), name.replace(".mp4", ""), fill="yellow")
    out = os.path.join(folder, "preview_sheet.jpg")
    sheet.save(out, quality=88)
    print(out, sheet.size, f"({len(thumbs)} клипов)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "clips",
         float(sys.argv[2]) if len(sys.argv) > 2 else 3.0)
