"""Сборка вертикального клипа 9:16: фон, геймплей, фейскам в углу, субтитры."""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass

from .analyze import FaceTrack
from .media import MediaInfo, ffmpeg
from .util import CommandError, ensure_dir, log, run

CORNER_SLOTS = ("br", "bl", "tr", "tl")


@dataclass
class Layout:
    width: int = 1080
    height: int = 1920
    cam_corner: str = "br"
    cam_size: int = 320
    cam_margin: int = 44
    captions_y: int = 1400        # анкор (низ) блока субтитров
    gameplay_y_shift: int = -90   # сдвиг геймплея от центра
    wallpaper_blur: int = 22
    wallpaper_dark: float = 0.12
    rounded: int = 26

    @property
    def cam_pos(self) -> tuple[int, int]:
        m = self.cam_margin
        size = self.cam_size
        if self.cam_corner == "br":
            return self.width - size - m, self.height - size - m
        if self.cam_corner == "bl":
            return m, self.height - size - m
        if self.cam_corner == "tr":
            return self.width - size - m, m
        return m, m


def cam_crop_rect(face: FaceTrack | None, info: MediaInfo) -> tuple[int, int, int, int] | None:
    """Квадратный кроп вокруг лица (с запасом на плечи), в пикселях исходника."""
    if face is None:
        return None
    x, y, w, h = face.box
    side = int(max(w * 2.15, h * 2.05))
    side = min(side, info.width, info.height)
    side = max(side, 160)
    if side % 2:
        side += 1
    cx = x + w // 2
    cy = int(y + h * 0.58)
    x0 = cx - side // 2
    y0 = cy - side // 2
    x0 = max(0, min(x0, info.width - side))
    y0 = max(0, min(y0, info.height - side))
    return int(x0), int(y0), int(side), int(side)


def _mask_and_frame(size: int, radius: int, cache_dir: str) -> tuple[str, str]:
    """PNG-маска со скруглением и PNG-рамка с тенью (кэшируются)."""
    from PIL import Image, ImageDraw, ImageFilter

    mask_path = os.path.join(cache_dir, f"cam_mask_{size}_{radius}.png")
    frame_path = os.path.join(cache_dir, f"cam_frame_{size}_{radius}.png")
    if os.path.exists(mask_path) and os.path.exists(frame_path):
        return mask_path, frame_path

    scale = 4  # суперсэмплинг для гладких краёв
    big = size * scale
    mask = Image.new("L", (big, big), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, big - 1, big - 1], radius=radius * scale, fill=255)
    mask = mask.resize((size, size), Image.LANCZOS)
    mask.save(mask_path)

    frame = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(frame)
    d.rounded_rectangle(
        [1, 1, size - 2, size - 2], radius=radius,
        outline=(255, 255, 255, 190), width=max(2, size // 110),
    )
    shadow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        [0, 0, size - 1, size - 1], radius=radius, fill=(0, 0, 0, 90)
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(size // 22))
    out = Image.new("RGBA", (size * 2, size * 2), (0, 0, 0, 0))
    out.alpha_composite(shadow, (int(size * 0.03), int(size * 0.04)))
    out.alpha_composite(frame, (size // 2, size // 2))
    out.save(frame_path)
    return mask_path, frame_path


def _subtitle_escape(path: str) -> str:
    """Экранирование пути для фильтра subtitles."""
    p = path.replace("\\", "/")
    p = p.replace(":", r"\:")
    p = p.replace("'", r"\'")
    return p


def build_command(
    src: str,
    out: str,
    start: float,
    duration: float,
    info: MediaInfo,
    layout: Layout,
    face: FaceTrack | None = None,
    ass_path: str | None = None,
    fonts_dir: str | None = None,
    crf: int = 21,
    preset: str = "veryfast",
    fps_cap: float = 30.0,
) -> list[str]:
    """Собирает команду ffmpeg для одного вертикального клипа."""
    W, H = layout.width, layout.height
    cam = cam_crop_rect(face, info) if face is not None else None
    cache_dir = ensure_dir(os.path.join(tempfile.gettempdir(), "narez-assets"))

    filters: list[str] = []
    # фон: исходник «по площади» + блюр + затемнение
    if cam is not None:
        filters.append("[0:v]split=3[bg][fg][cam_src]")
    else:
        filters.append("[0:v]split=2[bg][fg]")
    filters.append(
        f"[bg]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
        f"boxblur={layout.wallpaper_blur}:2,eq=brightness=-{layout.wallpaper_dark}:saturation=0.85[bgv0]"
    )
    filters.append(f"[bgv0]vignette=PI/5:mode=forward[bgv]")
    # геймплей: вписываем по ширине, ставим по центру (со сдвигом)
    filters.append(f"[fg]scale={W}:-2[fgv]")
    y_game = f"(H-h)/2{layout.gameplay_y_shift:+d}"
    filters.append(f"[bgv][fgv]overlay=0:{y_game}:shortest=1[base]")

    last = "base"
    if cam is not None:
        x0, y0, side, _ = cam
        mask_path, frame_path = _mask_and_frame(layout.cam_size, layout.rounded, cache_dir)
        filters.append(
            f"[cam_src]crop={side}:{side}:{x0}:{y0},"
            f"scale={layout.cam_size}:{layout.cam_size}:flags=lanczos,"
            f"setsar=1,format=rgba[cam_scaled]"
        )
        filters.append(f"[1:v]format=gray,scale={layout.cam_size}:{layout.cam_size}[cammask]")
        filters.append("[cam_scaled][cammask]alphamerge[cam_round]")
        cx, cy = layout.cam_pos
        pad = layout.cam_size // 2
        filters.append(f"[{last}][cam_round]overlay={cx}:{cy}:format=auto[withcam]")
        last = "withcam"
        # Рамка/тень — PNG размером 2S (S в центре), кладём с отрицательным отступом
        filters.append(f"[{last}][2:v]overlay={cx - pad}:{cy - pad}:format=auto[base2]")
        last = "base2"

    if ass_path:
        sub_filter = f"subtitles=filename={_subtitle_escape(ass_path)}"
        if fonts_dir:
            sub_filter += f":fontsdir={_subtitle_escape(fonts_dir)}"
        filters.append(f"[{last}]{sub_filter}[outv]")
        last = "outv"

    # Если ничего не навесили — просто переименуем поток
    if last == "base":
        filters.append("[base]null[outv]")
        last = "outv"

    inputs = ["-ss", f"{max(0.0, start):.3f}", "-t", f"{max(0.05, duration):.3f}", "-i", src]
    if cam is not None:
        mask_path, frame_path = _mask_and_frame(layout.cam_size, layout.rounded, cache_dir)
        inputs += ["-i", mask_path, "-i", frame_path]

    fps = info.fps or 30.0
    vf_fps = f",fps={min(fps, fps_cap):.3f}" if fps > fps_cap else ""
    filters.append(f"[{last}]format=yuv420p{vf_fps}[vout]")

    cmd = [
        ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        *inputs,
        "-filter_complex", ";".join(filters),
        "-map", "[vout]",
    ]
    if info.has_audio:
        cmd += ["-map", "0:a:0", "-c:a", "aac", "-b:a", "160k", "-ac", "2"]
    cmd += [
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-profile:v", "high", "-level", "4.2", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-shortest",
        out,
    ]
    return cmd


def render_clip(
    src: str,
    out: str,
    start: float,
    duration: float,
    info: MediaInfo,
    layout: Layout,
    face: FaceTrack | None = None,
    ass_path: str | None = None,
    fonts_dir: str | None = None,
    crf: int = 21,
    preset: str = "veryfast",
) -> str:
    ensure_dir(os.path.dirname(os.path.abspath(out)))
    cmd = build_command(
        src, out, start, duration, info, layout,
        face=face, ass_path=ass_path, fonts_dir=fonts_dir, crf=crf, preset=preset,
    )
    log(f"рендер {os.path.basename(out)} ({duration:.0f} c, 9:16)", "step")
    proc = run(cmd, check=False)
    if proc.returncode != 0:
        raise CommandError(cmd, proc.returncode, proc.stderr)
    return out
