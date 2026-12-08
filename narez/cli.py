"""CLI: narez — нарезка стрима на вертикальные клипы с фейскамом и субтитрами."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from .analyze import audio_features, decode_audio, transcribe, video_features
from .captions import CaptionStyle, build_ass, fonts_dir
from .compose import Layout, render_clip
from .media import extract_audio, ffmpeg, ffprobe, probe
from .select import build_signals, find_clips
from .util import ensure_dir, fmt_time, human_size, log

DEFAULT_SRC = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("video", nargs="?", default=None,
                   help="ссылка на видео (YouTube и др.) или путь к локальному файлу")
    p.add_argument("-o", "--out", default="clips", help="папка для результатов (по умолчанию ./clips)")
    p.add_argument("--min-len", type=float, default=30.0, help="минимальная длина клипа, сек (по умолчанию 30)")
    p.add_argument("--max-len", type=float, default=120.0, help="максимальная длина клипа, сек (по умолчанию 120)")
    p.add_argument("--count", type=int, default=6, help="сколько клипов нарезать (по умолчанию 6)")
    p.add_argument("--lang", default=None, help="язык речи для субтитров, напр. ru (по умолчанию — авто)")
    p.add_argument("--whisper-model", default=None,
                   help="модель распознавания faster-whisper: tiny/base/small/medium или путь к папке")
    p.add_argument("--no-captions", action="store_true", help="не вставлять субтитры")
    p.add_argument("--no-facecam", action="store_true", help="не искать лицо, не двигать стримера")
    p.add_argument("--corner", default="tr", choices=["br", "bl", "tr", "tl"],
                   help="угол для героя, по умолчанию правый нижний (br)")
    p.add_argument("--cam-size", type=int, default=340, help="размер «пузыря» с героем, px (по умолчанию 340)")
    p.add_argument("--look", default="chest", choices=["face", "chest", "full"],
                   help="крупность кропа героя: face / chest (по умолчанию) / full")
    p.add_argument("--captions-margin", type=int, default=110,
                   help="отступ субтитров от низа кадра, px (по умолчанию 200)")
    p.add_argument("--captions-top", action="store_true",
                   help="поставить субтитры сверху (по умолчанию — внизу)")
    p.add_argument("--layout", default="full", choices=["full", "strip"],
                   help="full — 9:16 с геймплеем по центру; strip — полоса со стримером и субтитрами снизу")
    p.add_argument("--game", default="fit", choices=["fit", "fill"],
                   help="fit — геймплей целиком (по умолчанию); fill — кроп под 9:16 по центру действия")
    p.add_argument("--width", type=int, default=1080, help="ширина итогового видео (1080 = 9:16)")
    p.add_argument("--height", type=int, default=1920, help="высота итогового видео")
    p.add_argument("--crf", type=int, default=21, help="качество x264 (меньше = лучше, 21 по умолчанию)")
    p.add_argument("--preset", default="veryfast", help="пресет x264 (veryfast по умолчанию)")
    p.add_argument("--font-size", type=int, default=74, help="размер шрифта субтитров")
    p.add_argument("--title", action="store_true",
                   help="показать заголовок-цитату в начале клипа (по умолчанию выключен)")
    p.add_argument("--start", default=None, help="ручной старт, если указан — анализ не нужен")
    p.add_argument("--end", default=None, help="ручной конец (только вместе с --start)")
    p.add_argument("--json", action="store_true", help="вывести план клипов в JSON")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="narez",
        description="Нарезает стрим/видео на вертикальные клипы 9:16 с фейскамом в углу и субтитрами.",
    )
    _add_common(parser)
    return parser


def resolve_source(src: str) -> str:
    """Локальный путь или ссылка -> скачанный файл."""
    if os.path.exists(src):
        return src
    if not (src.startswith("http://") or src.startswith("https://")):
        raise SystemExit(f"файл не найден: {src}")

    try:
        import yt_dlp  # noqa: F401
    except Exception:
        raise SystemExit(
            "для ссылок нужен yt-dlp:  pip install yt-dlp\n"
            "или скачайте видео и передайте путь к файлу"
        )

    ensure_dir("downloads")
    tmpl = os.path.join("downloads", "%(title).80s [%(id)s].%(ext)s")
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "-f", "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080]/bv*+ba/b",
        "--merge-output-format", "mp4",
        "--no-playlist",
        "--restrict-filenames",
        "-o", tmpl,
        "--print", "after_move:filepath",
        "--no-warnings",
        src,
    ]
    log("скачиваю видео", "step")
    from .util import CommandError, run

    proc = run(cmd, check=False)
    if proc.returncode != 0:
        raise CommandError(cmd, proc.returncode, proc.stderr)
    path = (proc.stdout or "").strip().splitlines()[-1] if proc.stdout.strip() else ""
    if not path or not os.path.exists(path):
        raise SystemExit(f"не удалось скачать видео:\n{proc.stderr[-800:]}")
    log(f"скачано: {path} ({human_size(os.path.getsize(path))})", "ok")
    return path


LAYOUT_CAPTION_MARGIN = 330   # при --layout strip субтитры стоят над полосой


def plan_clips(video_path: str, args) -> tuple[list, object, object, object]:
    info = probe(video_path)
    log(f"{os.path.basename(video_path)}: {info.width}x{info.height}, "
        f"{fmt_time(info.duration)}, {info.fps:.2f} fps", "info")

    t0 = time.time()
    wav = os.path.join(ensure_dir(".narez-work"), "audio.wav")
    extract_audio(video_path, wav, 16000)
    audio = audio_features(decode_audio(wav, 16000), 16000)
    log(f"звук проанализирован ({fmt_time(info.duration)})", "ok")

    video = None
    if not args.no_facecam or not args.no_captions:
        try:
            video = video_features(video_path, info=info, detect_face=not args.no_facecam)
            log("кадр проанализирован", "ok")
        except Exception as exc:
            log(f"анализ кадра не удался: {exc}", "warn")

    transcript = None
    if not args.no_captions:
        if args.lang is None:
            log("язык не задан — определяю автоматически", "info")
        try:
            transcript = transcribe(video_path, model=args.whisper_model, language=args.lang)
        except Exception as exc:
            log(f"распознавание речи не удалось: {exc}", "warn")
            transcript = None

    duration = info.duration
    if args.start:
        from .util import parse_span, parse_time

        start = parse_time(args.start)
        end = parse_time(args.end) if args.end else min(duration, start + args.max_len)
        clips = []
        from .select import Clip
        clips.append(Clip(start, min(end, duration), 1.0, "ручной диапазон"))
        return clips, info, video, transcript

    sig = build_signals(audio, video, transcript, duration)
    clips = find_clips(
        sig,
        min_len=args.min_len,
        max_len=args.max_len,
        target_len=min(max((args.min_len + args.max_len) / 2, 45.0), args.max_len),
        max_clips=args.count,
    )
    log(f"план готов за {time.time() - t0:.0f} c", "ok")
    return clips, info, video, transcript


def cmd_run(args) -> int:
    src = args.video or DEFAULT_SRC
    if not args.video:
        log(f"ссылка не указана — беру демо-ролик: {src}", "warn")

    video_path = resolve_source(src)
    clips, info, video, transcript = plan_clips(video_path, args)

    out_dir = ensure_dir(args.out)
    fonts = fonts_dir() if not args.no_captions else None
    if not args.no_captions and not fonts:
        log("не нашёл шрифт DejaVu — субтитры будут системным шрифтом", "warn")

    layout = Layout(
        width=args.width, height=args.height, cam_corner=args.corner, cam_size=args.cam_size,
        captions_margin=args.captions_margin,
        captions_reserved=max(0, int(args.captions_margin * 1.6) + 200),
        game_mode=args.game,
        strip=getattr(args, "layout", "full") == "strip",
    )
    face = video.face if video is not None else None
    if face is not None:
        log(f"герой найден: в кадре {face.corner}, стабильность {face.confidence:.0%}", "ok")
    elif not args.no_facecam and video is not None and video.salience:
        log("лицо не найдено — вырезаю героя по центру движухи", "warn")
        from .analyze import motion_track

        face = motion_track(video.salience, info)
    if args.no_facecam:
        face = None
    if face is None:
        log("герой не найден — собираю без «пузыря»", "warn")

    manifest = []
    base_name = os.path.splitext(os.path.basename(video_path))[0][:60]
    for i, clip in enumerate(clips, 1):
        if args.game == "fill":
            layout.hero_focus = _focus(video, clip, info)
        name = f"{base_name}_clip{i:02d}_{int(clip.duration)}s.mp4"
        out_path = os.path.join(out_dir, name)
        ass = None
        if not args.no_captions and transcript is not None:
            seg = _clip_transcript(transcript, clip.start, clip.end)
            if seg.available():
                ass = os.path.join(out_dir, name.replace(".mp4", ".ass"))
                style = CaptionStyle(font_size=args.font_size)
                margin = LAYOUT_CAPTION_MARGIN if layout.strip else layout.captions_margin
                build_ass(
                    seg, clip.duration, ass, style=style,
                    margin_v=margin,
                    alignment=8 if args.captions_top else 2,
                    title=(_clip_title(seg) or clip.reason) if args.title else "",
                )
        render_clip(
            video_path, out_path, clip.start, clip.duration, info, layout,
            face=face, ass_path=ass, fonts_dir=fonts, crf=args.crf, preset=args.preset,
            look=args.look,
        )
        size = os.path.getsize(out_path) if os.path.exists(out_path) else 0
        log(f"{name}  {fmt_time(clip.start)}–{fmt_time(clip.end)}  {human_size(size)}", "ok")
        manifest.append({
            "file": out_path, "start": round(clip.start, 2), "end": round(clip.end, 2),
            "score": round(clip.score, 3), "reason": clip.reason,
        })

    with open(os.path.join(out_dir, "clips.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    if args.json:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    log(f"готово: {len(manifest)} клип(ов) в {out_dir}/", "ok")
    return 0


def _focus(video, clip, info):
    """Куда кропить геймплей под 9:16 — самый живой участок кадра, кроме зоны героя."""
    from .analyze import focus_of

    return focus_of(video, clip.start, clip.end, info)


HYPE = ("ладно", "невозможно", "издеваетесь", "стоп", "что это", "как так",
        "вы видели", "вот это", "офиг", "жесть", "капец", "бигфут", "биг фут")


def _clip_title(seg) -> str:
    """Короткий цепляющий заголовок из самой «горячей» фразы клипа."""
    text = " ".join(t for _s, _e, t in seg.segments).strip()
    if not text:
        return ""
    lowered = text.lower()
    best, best_score = "", 0.0
    for sentence in text.replace("!", "!|").replace("?", "?|").split("|"):
        s = sentence.strip()
        if len(s) < 8:
            continue
        low = s.lower()
        score = sum(1.6 for word in HYPE if word in low) + s.count("!") * 0.6 + s.count("?") * 0.4
        if score > best_score:
            best, best_score = s, score
    if not best:
        best = max(text.replace("!", "!|").replace("?", "?|").split("|"), key=len).strip()
    best = best.strip(" ,.!?…—-")
    if len(best) > 46:
        best = best[:44].rsplit(" ", 1)[0] + "…"
    return f"«{best}»" if best else ""


def _clip_transcript(transcript, start: float, end: float):
    """Сдвигает таймкоды транскрипта в локальное время клипа."""
    from .analyze import Transcript

    out = Transcript(language=transcript.language)
    for s, e, text in transcript.segments:
        if e <= start or s >= end:
            continue
        out.segments.append((max(0.0, s - start), min(end, e) - start, text))
    for s, e, word in transcript.words:
        if e <= start or s >= end:
            continue
        out.words.append((max(0.0, s - start), min(end, e) - start, word))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_len < args.min_len:
        parser.error("--max-len не может быть меньше --min-len")
    if args.min_len < 5:
        parser.error("--min-len слишком маленький, минимум 5 секунд")
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
