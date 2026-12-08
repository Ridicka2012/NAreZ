"""Работа с медиа через ffmpeg/ffprobe: пробинг, кадры, звук."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import Iterator

from .util import log

_FFMPEG_CACHE: str | None = None
_FFPROBE_CACHE: str | None = None
_FFPROBE_CHECKED = False


def ffmpeg() -> str:
    """Путь к ffmpeg: $NAREZ_FFMPEG -> PATH -> imageio-ffmpeg."""
    global _FFMPEG_CACHE
    if _FFMPEG_CACHE:
        return _FFMPEG_CACHE
    candidate = os.environ.get("NAREZ_FFMPEG") or shutil.which("ffmpeg")
    if not candidate:
        try:  # запасной вариант: колесо imageio-ffmpeg таскает статический ffmpeg
            import imageio_ffmpeg

            candidate = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            candidate = None
    if not candidate or not os.path.exists(candidate):
        raise RuntimeError(
            "не нашёл ffmpeg. Установите его (apt install ffmpeg / brew install ffmpeg) "
            "или задайте путь через NAREZ_FFMPEG"
        )
    _FFMPEG_CACHE = candidate
    return candidate


def ffprobe() -> str | None:
    """Путь к ffprobe или None (тогда пробинг парсит вывод ffmpeg)."""
    global _FFPROBE_CACHE, _FFPROBE_CHECKED
    if _FFPROBE_CHECKED:
        return _FFPROBE_CACHE
    _FFPROBE_CHECKED = True
    _FFPROBE_CACHE = os.environ.get("NAREZ_FFPROBE") or shutil.which("ffprobe")
    return _FFPROBE_CACHE


@dataclass
class MediaInfo:
    path: str
    duration: float
    width: int
    height: int
    fps: float
    video_codec: str = ""
    audio_codec: str = ""
    sample_rate: int = 48000
    has_audio: bool = True

    @property
    def aspect(self) -> float:
        return self.width / self.height if self.height else 0.0


_FPS_RE = re.compile(r"([\d.]+)\s*fps")
_DUR_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)")
_DIM_RE = re.compile(r"Video:.*?(\d{2,5})x(\d{2,5})")


def probe(path: str) -> MediaInfo:
    """Возвращает MediaInfo. Использует ffprobe, при отсутствии — парсит ffmpeg."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"файл не найден: {path}")

    if ffprobe():
        proc = subprocess.run(
            [
                ffprobe(), "-v", "error", "-print_format", "json",
                "-show_format", "-show_streams", path,
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
        )
        if proc.returncode == 0:
            data = json.loads(proc.stdout or "{}")
            streams = data.get("streams", [])
            video = next((s for s in streams if s.get("codec_type") == "video"), None)
            audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
            if video:
                fps = _parse_fps(video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/1")
                duration = float(data.get("format", {}).get("duration") or video.get("duration") or 0.0)
                return MediaInfo(
                    path=path,
                    duration=duration,
                    width=int(video.get("width") or 0),
                    height=int(video.get("height") or 0),
                    fps=fps,
                    video_codec=video.get("codec_name", ""),
                    audio_codec=(audio or {}).get("codec_name", ""),
                    sample_rate=int((audio or {}).get("sample_rate") or 48000),
                    has_audio=audio is not None,
                )
            raise RuntimeError(f"в файле нет видеодорожки: {path}")

    # Фолбэк: ffmpeg -i печатает всё нужное в stderr
    proc = subprocess.run(
        [ffmpeg(), "-hide_banner", "-i", path],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
    )
    text = proc.stderr
    dur_m = _DUR_RE.search(text)
    dim_m = _DIM_RE.search(text)
    if not dur_m or not dim_m:
        raise RuntimeError(f"не удалось прочитать параметры видео: {path}\n{text[-800:]}")
    duration = int(dur_m.group(1)) * 3600 + int(dur_m.group(2)) * 60 + float(dur_m.group(3))
    fps_m = _FPS_RE.search(text)
    return MediaInfo(
        path=path,
        duration=duration,
        width=int(dim_m.group(1)),
        height=int(dim_m.group(2)),
        fps=float(fps_m.group(1)) if fps_m else 30.0,
        has_audio="Audio:" in text,
    )


def _parse_fps(rate: str) -> float:
    try:
        if "/" in rate:
            num, den = rate.split("/")
            den_f = float(den)
            return float(num) / den_f if den_f else 0.0
        return float(rate)
    except Exception:
        return 0.0


def iter_frames(path: str, fps_sample: float, width: int = 480, info: MediaInfo | None = None
                ) -> Iterator[tuple[float, "object"]]:
    """Генератор (время_в_секундах, кадр BGR numpy) с прореживанием fps_sample.

    Кадры отдаются уменьшенными по ширине (высота подбирается автоматически).
    """
    import numpy as np

    info = info or probe(path)
    src_w, src_h = info.width, info.height
    out_h = int(round(width * src_h / max(1, src_w) / 2) * 2)
    out_h = max(2, out_h)

    vf = f"fps={fps_sample:.6f},scale={width}:{out_h}"
    cmd = [
        ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", path, "-an", "-sn", "-vf", vf,
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frame_bytes = width * out_h * 3
    idx = 0
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape(out_h, width, 3)
            yield idx / fps_sample, frame
            idx += 1
    finally:
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass
        proc.kill()
        proc.wait(timeout=10)


def extract_audio(path: str, out_wav: str, sample_rate: int = 16000, channels: int = 1) -> str:
    """Достаёт моно-дорожку в WAV (для анализа и распознавания)."""
    cmd = [
        ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", path, "-vn", "-sn", "-dn",
        "-ac", str(channels), "-ar", str(sample_rate), "-c:a", "pcm_s16le", out_wav,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"не удалось извлечь звук:\n{proc.stderr[-800:]}")
    return out_wav


def cut_audio(src: str, out_wav: str, start: float, duration: float, sample_rate: int = 16000) -> str:
    """Вырезает кусок звука в WAV (без перекодирования видео)."""
    cmd = [
        ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-ss", f"{max(0.0, start):.3f}", "-t", f"{max(0.01, duration):.3f}",
        "-i", src, "-vn", "-sn", "-dn",
        "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", out_wav,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"не удалось вырезать звук:\n{proc.stderr[-800:]}")
    return out_wav


def grab_frame(path: str, time_s: float, out_png: str, width: int = 540) -> str:
    """Сохраняет один кадр в PNG (для превью/проверок)."""
    cmd = [
        ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-ss", f"{max(0.0, time_s):.3f}", "-i", path, "-frames:v", "1",
        "-vf", f"scale={width}:-2", out_png,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace")
    if proc.returncode != 0:
        log(f"не удалось взять кадр: {proc.stderr.strip()[-300:]}", "warn")
    return out_png
