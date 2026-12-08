"""Синтетическое «стримовое» видео для тестов и демонстрации.

Собирает ~140 секунд: геймплей-подобный фон, статичный фейскам в левом нижнем углу,
вспышки/движение в «смешных» местах и голос стримера (если передан файл с речью).

Запуск:
    python tests/make_demo.py demo/demo_stream.mp4 [--voice voice.wav]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from narez.media import ffmpeg  # noqa: E402
from narez.util import ensure_dir, run  # noqa: E402

# «Смешные» моменты: (центр, ширина) в секундах — здесь вспышки и крики
HOT = [(18, 6), (47, 8), (78, 7), (112, 9)]
DURATION = 140
CAM = 420


def _video_filter(face_image: str | None = None) -> str:
    fc = []
    fc.append(
        f"color=c=0x101420:s=1920x1080:d={DURATION}:r=30,"
        f"drawbox=x=120:y=90:w=680:h=380:color=0x1d2a44:t=fill,"
        f"drawbox=x=860:y=150:w=520:h=300:color=0x24324f:t=fill,"
        f"drawgrid=w=120:h=120:t=2:c=0x2c3d5e@0.55[gp1]"
    )
    fc.append(
        "[gp1]drawbox=x='140+abs(sin(t/3))*600':y='620+120*sin(t/2)':w=340:h=240:"
        "color=0x35507a@0.9:t=fill[gp2]"
    )
    fc.append(
        "[gp2]drawbox=x='1100+200*sin(t/1.7)':y='700+160*cos(t/2.3)':w=260:h=180:"
        "color=0x6a3fb0@0.9:t=fill[gp3]"
    )
    prev = "gp3"
    for i, (center, width) in enumerate(HOT):
        fc.append(
            f"[{prev}]drawbox=x=0:y=0:w=1920:h=1080:color=white@0.30:t=fill:"
            f"enable='between(t,{center - width / 2},{center + width / 2})'[fl{i}]"
        )
        prev = f"fl{i}"
    fc.append(f"[{prev}]drawbox=x='60+40*sin(t*2)':y=980:w=1800:h=8:color=0x55aaff@0.8:t=fill[gp]")

    # фейскам в левом нижнем углу: реальное фото (если есть) или нарисованное лицо
    if face_image:
        fc.append(
            f"[1:v]scale={CAM}:{CAM}:force_original_aspect_ratio=increase,crop={CAM}:{CAM},"
            "format=yuv420p[cam0]"
        )
        fx, fy = 70, 1080 - CAM - 70
        fc.append(
            f"[gp][cam0]overlay=x='{fx}+6*sin(t*1.7)':y='{fy}+5*cos(t*1.3)':"
            "eof_action=repeat:shortest=0[game]"
        )
    else:
        cx, cy = CAM // 2, CAM // 2
        fc.append(
            f"color=c=0x2b1b3d:s={CAM}x{CAM}:d={DURATION}:r=30,"
            f"drawbox=x='{cx - 90}+18*sin(t*1.3)':y='{cy - 80}+14*cos(t*1.1)':w=180:h=200:"
            "color=0xE8B49A:t=fill,"
            f"drawbox=x='{cx - 70}+18*sin(t*1.3)':y='{cy - 30}+14*cos(t*1.1)':w=30:h=12:color=0x222222:t=fill,"
            f"drawbox=x='{cx + 40}+18*sin(t*1.3)':y='{cy - 30}+14*cos(t*1.1)':w=30:h=12:color=0x222222:t=fill,"
            f"drawbox=x='{cx - 40}+18*sin(t*1.3)':y='{cy + 60}+14*cos(t*1.1)':w=80:h=14:color=0x8B4A3A:t=fill,"
            "drawtext=text='facecam':fontsize=26:fontcolor=white@0.45:x=(w-text_w)/2:y=h-44[cam0]"
        )
        fc.append(f"[gp][cam0]overlay=70:1080-{CAM}-70[game]")
    prev = "game"
    for i, (center, width) in enumerate(HOT):
        fc.append(
            f"[{prev}]drawtext=text='MOMENT {i + 1}':fontsize=64:fontcolor=0xFFFF00:"
            f"box=1:boxcolor=black@0.6:boxborderw=18:x=(w-text_w)/2:y=80:"
            f"enable='between(t,{center - width / 2},{center + width / 2})'[v{i}]"
        )
        prev = f"v{i}"
    fc.append(f"[{prev}]format=yuv420p[vout]")
    return ";".join(fc)


def _audio_filter(has_voice: bool) -> str:
    """Голос + фоновый «геймплейный» шум + всплески в горячих точках."""
    parts = []
    srcs = []
    if has_voice:
        parts.append("[0:a]aresample=44100,pan=stereo|c0=c0|c1=c0,volume=1.0[voice]")
        srcs.append("[voice]")
    parts.append(
        f"anoisesrc=c=pink:r=44100:a=0.01:d={DURATION},lowpass=f=600,volume=0.5[noise]"
    )
    srcs.append("[noise]")
    spikes = "+".join(f"max(0,1-abs(t-{c})/{w})" for c, w in HOT)
    parts.append(
        f"aevalsrc='0.8*min(1,{spikes})*sin(2*PI*(170+40*sin(0.7*t))*t)':s=44100:d={DURATION}[spike]"
    )
    srcs.append("[spike]")
    if len(srcs) > 1:
        parts.append(f"{''.join(srcs)}amix=inputs={len(srcs)}:normalize=0:duration=longest,"
                     "alimiter=limit=0.95[aout]")
    else:
        parts.append("[spike]alimiter=limit=0.95[aout]")
    return ";".join(parts)


def build(out_path: str, voice: str | None = None, face_image: str | None = None,
          voice_dir: str | None = None) -> str:
    ensure_dir(os.path.dirname(os.path.abspath(out_path)))
    has_voice = bool(voice and os.path.exists(voice))
    if face_image is None:
        default_face = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "demo", "facecam_sample.jpg"))
        face_image = default_face if os.path.exists(default_face) else None

    a_filter = _audio_filter(has_voice)
    cmd = [ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
           "-f", "lavfi", "-i", f"color=c=0x101420:s=1920x1080:d={DURATION}:r=30"]
    if face_image:
        cmd += ["-loop", "1", "-framerate", "30", "-t", str(DURATION), "-i", face_image]
    if has_voice:
        cmd += ["-i", voice]
    if voice_dir:
        # несколько коротких реплик в разных местах таймлайна
        clips = sorted(glob.glob(os.path.join(voice_dir, "m*.mp3")))
        ats = [3, 18, 45, 78, 111]
        for path in clips:
            cmd += ["-i", path]
        index = 3 if has_voice else 2
        parts = []
        parts.append(
            f"anoisesrc=c=pink:r=44100:a=0.01:d={DURATION},lowpass=f=600,volume=0.5[noise]"
        )
        spikes = "+".join(f"max(0,1-abs(t-{c})/{w})" for c, w in HOT)
        parts.append(
            f"aevalsrc='0.8*min(1,{spikes})*sin(2*PI*(170+40*sin(0.7*t))*t)':s=44100:d={DURATION}[spike]"
        )
        for i, (path, at) in enumerate(zip(clips, ats)):
            parts.append(
                f"[{index + i}:a]aresample=44100,pan=stereo|c0=c0|c1=c0,volume=2.0,"
                f"adelay={int(at * 1000)}|{int(at * 1000)}[a{i}]"
            )
        mix = "[noise][spike]" + "".join(f"[a{i}]" for i in range(len(clips)))
        parts.append(f"{mix}amix=inputs={len(clips) + 2}:normalize=0:duration=longest,"
                     "alimiter=limit=0.95[aout]")
        a_filter = ";".join(parts)
    cmd += [
        "-filter_complex", _video_filter(face_image) + ";" + a_filter,
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k", "-r", "30", "-t", str(DURATION),
        out_path,
    ]
    proc = run(cmd, check=False)
    if proc.returncode != 0:
        raise SystemExit("ffmpeg упал:\n" + proc.stderr[-2500:])
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="demo/demo_stream.mp4")
    ap.add_argument("--voice", default=None, help="файл с речью стримера (wav/mp3)")
    ap.add_argument("--face", default=None, help="картинка фейскама (по умолчанию demo/facecam_sample.jpg)")
    ap.add_argument("--voice-dir", default=None, help="каталог с репликами m0.mp3, m1.mp3 ...")
    args = ap.parse_args()
    print(build(args.out, args.voice, args.face, args.voice_dir))
