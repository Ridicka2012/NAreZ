"""Сборка вертикального клипа 9:16: геймплей + «пузырь» с героем + субтитры внизу.

Схема кадра (1080×1920):

    ┌──────────────────────────┐
    │      геймплей (вписан)   │
    │                          │
    │                          │
    │                          │
    │              ╭────────╮  │  ← герой в правом нижнем углу,
    │              │ герой  │  │    ПОВЕРХ геймплея (не перекрывает
    │              ╰────────╯  │    центр и нижнюю треть с субтитрами)
    │   СУБТИТРЫ (внизу)       │
    └──────────────────────────┘
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass

from .analyze import FaceTrack
from .media import MediaInfo, ffmpeg
from .util import CommandError, ensure_dir, log, run

CORNERS = ("br", "bl", "tr", "tl")


@dataclass
class Layout:
    width: int = 1080
    height: int = 1920
    # герой («пузырь» поверх геймплея)
    cam_corner: str = "br"       # правый нижний угол
    cam_size: int = 340          # сторона квадрата, px
    cam_margin: int = 44
    # субтитры — внизу
    captions_margin: int = 110   # отступ блока субтитров от низа кадра
    captions_align: int = 2      # 2 = снизу по центру (ASS alignment)
    captions_reserved: int = 330  # столько px снизу держим свободными под субтитры
    # геометрия геймплея
    gameplay_gap: int = 100      # зазор сверху/снизу в режиме fit
    gameplay_shift_x: int = 0
    gameplay_shift_y: int = -60
    game_mode: str = "fit"       # fit — верх = геймплей 9:16, низ = полоса со стримером и субтитрами
    strip: bool = False          # низ кадра: полоса из исходника (стример + его субтитры)
    strip_opacity: float = 0.70
    strip_src_frac: float = 0.42  # какую долю нижней части исходника показываем в полосе

    def strip_size(self, info: MediaInfo) -> tuple[int, int]:
        """Размер полосы в готовом кадре: (ширина, высота)."""
        src_h = max(120, int(round(info.height * self.strip_src_frac)))
        return self.width, _even(src_h * self.width / info.width)
    hero_focus: tuple[float, float] | None = None   # куда наводить кроп (px исходника)
    wallpaper_blur: int = 24
    wallpaper_dark: float = 0.16
    rounded: int = 28
    cam_ring: int = 6

    @property
    def cam_pos(self) -> tuple[int, int]:
        """Позиция «пузыря»: в нижних углах он поднимается над субтитрами."""
        m = self.cam_margin
        size = self.cam_size
        bottom_y = self.height - size - m - self.captions_reserved
        if self.cam_corner == "br":
            return self.width - size - m, bottom_y
        if self.cam_corner == "bl":
            return m, bottom_y
        if self.cam_corner == "tr":
            return self.width - size - m, m
        return m, m

    def game_rect(self, info: MediaInfo) -> tuple[int, int, int, int]:
        """Куда встанет геймплей в режиме fit: (x, y, w, h) с пропорциями источника."""
        if self.strip:
            top_h = self.height - self.strip_size(info)[1]
            scale = min(self.width / info.width, top_h / info.height)
            w = _even(info.width * scale)
            h = _even(info.height * scale)
            return (self.width - w) // 2, 0, w, h
        max_w = self.width
        max_h = self.height - 2 * self.gameplay_gap
        scale = min(max_w / info.width, max_h / info.height)
        w = _even(info.width * scale)
        h = _even(info.height * scale)
        x = (self.width - w) // 2 + self.gameplay_shift_x
        y = (self.height - h) // 2 + self.gameplay_shift_y
        x = max(0, min(self.width - w, x))
        y = max(0, min(self.height - h, y))
        return x, y, w, h

    def game_fill(self, info: MediaInfo) -> tuple[int, int, int, int, int, int]:
        """Режим fill: масштаб «cover» и окно внутри него.

        Возвращает (scaled_w, scaled_h, crop_w, crop_h, crop_x, crop_y) в пикселях после
        масштаба. Если включена полоса снизу, окно занимает только верх кадра над ней.
        """
        strip_h = self.strip_size(info)[1] if self.strip else 0
        vis_h = self.height - strip_h
        k = max(self.width / info.width, vis_h / info.height)
        sw, sh = _even(info.width * k), _even(info.height * k)
        fx, fy = self.hero_focus if self.hero_focus else (info.width / 2, info.height / 2)
        cx = max(0.0, min(float(sw - self.width), fx * k - self.width / 2))
        cy = max(0.0, min(float(sh - vis_h), fy * k - vis_h / 2))
        return (sw, sh, self.width, _even(vis_h),
                int(round(cx / 2) * 2), int(round(cy / 2) * 2))


def _even(v: float) -> int:
    return int(round(v / 2) * 2)


def hero_crop_rect(track: FaceTrack | None, info: MediaInfo, t: float = 0.0,
                   look: str = "chest") -> tuple[int, int, int, int] | None:
    """Квадратный кроп вокруг героя в момент t: (x, y, side, side) в px исходника.

    look: face  — только голова, chest/waist — с плечами и торсом (по умолчанию),
          full — с запасом, «по пояс».
    """
    if track is None:
        return None
    box = track.box_at(t) or track.box
    if not box:
        return None
    x, y, w, h = box

    if look == "face":
        side = w * 1.8
        anchor_y = y + h * 0.5
    elif look == "full":
        side = w * 3.6
        anchor_y = y + h * 1.9
    else:  # chest / waist
        side = w * 2.8
        anchor_y = y + h * 1.35

    side_i = int(min(side, info.width, info.height))
    side_i = max(_even(side_i), 64)
    cx = x + w // 2
    x0 = int(max(0, min(info.width - side_i, cx - side_i // 2)))
    y0 = int(max(0, min(info.height - side_i, anchor_y - side_i * 0.46)))
    return x0, y0, side_i, side_i


def _hero_overlay(size: int, radius: int, ring: int, cache_dir: str) -> tuple[str, str]:
    """Маска со скруглением и PNG-рамка/тень под неё (кэшируются)."""
    from PIL import Image, ImageDraw, ImageFilter

    mask_path = os.path.join(cache_dir, f"hero_mask_{size}_{radius}.png")
    frame_path = os.path.join(cache_dir, f"hero_ring_{size}_{radius}_{ring}.png")
    if os.path.exists(mask_path) and os.path.exists(frame_path):
        return mask_path, frame_path

    ss = 4  # суперсэмплинг, чтобы края были гладкими
    big = size * ss
    mask = Image.new("L", (big, big), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, big - 1, big - 1], radius=radius * ss, fill=255)
    mask.resize((size, size), Image.LANCZOS).save(mask_path)

    # рамка: градиентное кольцо + тень. Холст 2S, квадрат S в центре.
    canvas = Image.new("RGBA", (size * 2, size * 2), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (size * 2, size * 2), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        [size // 2 + 6, size // 2 + 10, size // 2 + size + 6, size // 2 + size + 10],
        radius=radius, fill=(0, 0, 0, 110),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(max(6, size // 26)))
    canvas.alpha_composite(shadow)

    ring_layer = Image.new("RGBA", (size * 2, size * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(ring_layer)
    d.rounded_rectangle(
        [size // 2, size // 2, size // 2 + size - 1, size // 2 + size - 1],
        radius=radius, outline=(255, 255, 255, 235), width=ring,
    )
    canvas.alpha_composite(ring_layer)
    canvas.save(frame_path)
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
    look: str = "chest",
) -> list[str]:
    """Команда ffmpeg для одного вертикального клипа."""
    W, H = layout.width, layout.height
    cam = hero_crop_rect(face, info, start + min(1.0, duration / 2), look) if face is not None else None
    cache_dir = ensure_dir(os.path.join(tempfile.gettempdir(), "narez-assets"))

    gx, gy, gw, gh = layout.game_rect(info)
    filters: list[str] = []

    # 0:v — исходник. Разветвляем: фон / геймплей / герой
    parts = 3 if cam is not None else 2
    if layout.strip:
        parts += 1
    labels = "[bg][fgraw]" + ("[herosrc]" if cam is not None else "") + ("[stripraw]" if layout.strip else "")
    filters.append(f"[0:v]split={parts}{labels}")

    # фон: заполняем весь кадр, размываем, притемняем
    filters.append(
        f"[bg]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
        f"gblur=sigma={layout.wallpaper_blur},eq=brightness=-{layout.wallpaper_dark}:"
        "saturation=0.75[bgv]"
    )
    # полоса снизу: НИЖНЯЯ часть исходника (стример + его субтитры), на всю ширину
    if layout.strip:
        _sw, sh = layout.strip_size(info)
        src_h = max(120, int(round(info.height * layout.strip_src_frac)))
        filters.append(
            f"[stripraw]crop={info.width}:{src_h}:0:{info.height - src_h},"
            f"scale={W}:{sh}:flags=lanczos,setsar=1,format=yuva420p,"
            f"colorchannelmixer=aa={layout.strip_opacity:.2f}[stripv]"
        )
    # геймплей: либо целиком (fit), либо кроп под 9:16 с центром на действии (fill)
    if layout.game_mode == "fill":
        sw, sh, cw, ch, cx, cy = layout.game_fill(info)
        filters.append(
            f"[fgraw]scale={sw}:{sh}:flags=lanczos,crop={cw}:{ch}:{cx}:{cy},setsar=1[fgv]"
        )
        filters.append("[bgv][fgv]overlay=0:0:shortest=1[canvas]")
    else:
        filters.append(f"[fgraw]scale={gw}:{gh}:flags=lanczos,setsar=1[fgv]")
        filters.append(f"[bgv][fgv]overlay={gx}:{gy}:shortest=1[canvas]")
    last = "canvas"

    if layout.strip:
        _sw, sh2 = layout.strip_size(info)
        filters.append(f"[{last}][stripv]overlay=0:{H - sh2}:format=auto[striped]")
        last = "striped"

    if cam is not None:
        x0, y0, side, _ = cam
        mask_path, ring_path = _hero_overlay(layout.cam_size, layout.rounded, layout.cam_ring, cache_dir)
        filters.append(
            f"[herosrc]crop={side}:{side}:{x0}:{y0},"
            f"scale={layout.cam_size}:{layout.cam_size}:flags=lanczos,setsar=1,format=rgba[hero_scaled]"
        )
        filters.append(f"[1:v]format=gray,scale={layout.cam_size}:{layout.cam_size}[heromask]")
        filters.append("[hero_scaled][heromask]alphamerge[hero_round]")
        hx, hy = layout.cam_pos
        pad = layout.cam_size // 2
        filters.append(f"[{last}][hero_round]overlay={hx}:{hy}:format=auto[withhero]")
        filters.append(f"[withhero][2:v]overlay={hx - pad}:{hy - pad}:format=auto[hero_done]")
        last = "hero_done"

    if ass_path:
        sub_filter = f"subtitles=filename={_subtitle_escape(ass_path)}"
        if fonts_dir:
            sub_filter += f":fontsdir={_subtitle_escape(fonts_dir)}"
        filters.append(f"[{last}]{sub_filter}[subbed]")
        last = "subbed"

    inputs = ["-ss", f"{max(0.0, start):.3f}", "-t", f"{max(0.05, duration):.3f}", "-i", src]
    if cam is not None:
        mask_path, ring_path = _hero_overlay(layout.cam_size, layout.rounded, layout.cam_ring, cache_dir)
        inputs += ["-i", mask_path, "-i", ring_path]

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
    look: str = "chest",
) -> str:
    ensure_dir(os.path.dirname(os.path.abspath(out)))
    cmd = build_command(
        src, out, start, duration, info, layout,
        face=face, ass_path=ass_path, fonts_dir=fonts_dir, crf=crf, preset=preset, look=look,
    )
    log(f"рендер {os.path.basename(out)} ({duration:.0f} c, 9:16)", "step")
    proc = run(cmd, check=False)
    if proc.returncode != 0:
        raise CommandError(cmd, proc.returncode, proc.stderr)
    return out
