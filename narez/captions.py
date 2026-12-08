"""Генерация ASS-субтитров: «карточки» по 3-6 слов с подсветкой текущего слова."""
from __future__ import annotations

import os
from dataclasses import dataclass

from .analyze import Transcript

DEFAULT_FONT = "DejaVu Sans"


@dataclass
class CaptionStyle:
    font: str = DEFAULT_FONT
    font_size: int = 74
    primary: str = "&H00FFFFFF"      # обычный текст (BGR!)
    accent: str = "&H0000D7FF"       # активное слово (янтарный)
    outline: str = "&H00000000"
    outline_w: float = 5.0
    shadow: float = 1.5
    margin_lr: int = 60
    margin_v: int = 110          # отступ от низа кадра (субтитры внизу)
    alignment: int = 2           # 2 = нижний центр (внизу кадра)
    max_chars: int = 24
    max_words: int = 4
    uppercase: bool = False
    background: bool = True      # полупрозрачные подложки под словами
    background_color: str = "&H73000000"   # чёрный, ~55% альфы


def _ass_time(t: float) -> str:
    t = max(0.0, t)
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h:d}:{m:02d}:{s:05.2f}"


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", "\\N")


def _chunk_words(words: list, style: CaptionStyle) -> list[list]:
    """Группирует слова в карточки по длине/паузам."""
    chunks: list[list] = []
    cur: list = []
    for w in words:
        start, end, token = w
        if cur:
            pause = start - cur[-1][1]
            text_len = sum(len(x[2]) + 1 for x in cur) + len(token)
            if pause > 0.55 or text_len > style.max_chars or len(cur) >= style.max_words:
                chunks.append(cur)
                cur = []
        cur.append((start, end, token))
        # Разрыв после знака конца фразы
        if token.rstrip("»«\"')").endswith((".", "!", "?", "…", ",")) and len(cur) >= 3:
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def build_ass(transcript: Transcript | None, duration: float, out_path: str,
              style: CaptionStyle | None = None, margin_v: int | None = None,
              alignment: int | None = None,
              title: str = "", title_until: float = 3.0,
              play_w: int = 1080, play_h: int = 1920) -> str | None:
    """Пишет .ass файл. Возвращает путь либо None, если текста нет."""
    style = style or CaptionStyle()
    if margin_v is not None:
        style.margin_v = int(margin_v)
    if alignment is not None:
        style.alignment = int(alignment)
    words = []
    if transcript is not None and transcript.available():
        words = [w for w in transcript.words_between(0.0, duration) if w[2].strip()]
    if not words:
        return None

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {play_w}
PlayResY: {play_h}
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{style.font},{style.font_size},{style.primary},{style.primary},{style.outline},&H64000000,-1,0,0,0,100,100,1,0,1,{style.outline_w},{style.shadow},{style.alignment},{style.margin_lr},{style.margin_lr},{style.margin_v},1
Style: Title,{style.font},{int(style.font_size * 0.62)},&H00FFFFFF,&H00FFFFFF,&H00000000,&H78000000,-1,0,0,0,100,100,1,0,1,4,2,8,60,60,70,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events: list[str] = []
    if title:
        events.append(
            f"Dialogue: 1,{_ass_time(0)},{_ass_time(min(duration, title_until))},Title,,0,0,0,,"
            f"{{\\fad(220,320)}}{_escape(title)}"
        )

    chunks = _chunk_words(words, style)
    for ci, chunk in enumerate(chunks):
        next_chunk_start = chunks[ci + 1][0][0] if ci + 1 < len(chunks) else duration
        if len(chunk) == 1:
            start, end, token = chunk[0]
            text = _escape(token.upper() if style.uppercase else token)
            if style.background:
                text = f"{{\\bord14\\3c{style.background_color}}}{text}{{\\bord{style.outline_w}\\3c{style.outline}}}"
            events.append(
                f"Dialogue: 0,{_ass_time(start)},{_ass_time(max(end, start + 0.35))},Cap,,0,0,0,,"
                f"{{\\fad(60,0)}}{text}"
            )
            continue
        # одна карточка -> несколько событий, в каждом подсвечено своё слово
        for i, (start, end, _tok) in enumerate(chunk):
            nxt = chunk[i + 1][0] if i + 1 < len(chunk) else None
            seg_end = nxt if nxt is not None else max(end, start + 0.4) + 0.18
            # не залезаем на следующую карточку и не выходим за клип
            seg_end = min(seg_end, next_chunk_start, duration)
            seg_start = max(0.0, start)
            if seg_end - seg_start < 0.08:
                continue
            parts = []
            for j, (_s, _e, token) in enumerate(chunk):
                t = _escape(token.upper() if style.uppercase else token)
                if style.background:
                    t = f"{{\\bord14\\3c{style.background_color}}}{t}{{\\bord{style.outline_w}\\3c{style.outline}}}"
                if j == i:
                    parts.append(f"{{\\c{style.accent}\\fscx106\\fscy106}}{t}{{\\c{style.primary}\\fscx100\\fscy100}}")
                else:
                    parts.append(t)
            events.append(
                f"Dialogue: 0,{_ass_time(seg_start)},{_ass_time(seg_end)},Cap,,0,0,0,,"
                f"{' '.join(parts)}"
            )

    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(header)
        fh.write("\n".join(events))
        fh.write("\n")
    return out_path


def fonts_dir() -> str | None:
    """Каталог со шрифтом DejaVu (там точно есть кириллица)."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu",
        "/usr/share/fonts/TTF",
        "/usr/share/fonts",
        "/Library/Fonts",
        "C:/Windows/Fonts",
    ]
    for path in candidates:
        if os.path.isdir(path):
            for root, _dirs, files in os.walk(path):
                if any(f.lower().startswith("dejavusans") for f in files):
                    return root
    return None
