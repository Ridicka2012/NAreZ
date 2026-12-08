"""Тесты на разбор времени, выбор моментов, субтитры и сборку ffmpeg-команды."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from narez.analyze import FaceTrack, Transcript  # noqa: E402
from narez.captions import CaptionStyle, build_ass  # noqa: E402
from narez.compose import Layout, build_command, cam_crop_rect  # noqa: E402
from narez.media import MediaInfo  # noqa: E402
from narez.select import Signals, build_signals, find_clips, snap_to_silence  # noqa: E402
from narez.util import fmt_time, human_size, parse_span, parse_time  # noqa: E402


# ---------------------------------------------------------------- время

@pytest.mark.parametrize("text,expected", [
    ("75", 75.0), ("1:15", 75.0), ("01:02:03", 3723.0), ("1:02:03.5", 3723.5), ("0:00:30.25", 30.25),
])
def test_parse_time(text, expected):
    assert parse_time(text) == pytest.approx(expected)


def test_parse_span():
    assert parse_span("1:02:10-1:03:00") == (3730.0, 3780.0)
    assert parse_span("10–40") == (10.0, 40.0)
    with pytest.raises(ValueError):
        parse_span("40-10")


def test_formatters():
    assert fmt_time(5) == "00:05"
    assert fmt_time(3675) == "1:01:15"
    assert human_size(1536) == "1.5 КБ"


# ---------------------------------------------------------------- выбор моментов

def _signals(duration=300.0, spike_at=150.0, grid=0.5):
    n = int(duration / grid)
    score = np.zeros(n, dtype=np.float32)
    words = np.zeros(n, dtype=np.float32)
    spikes = np.zeros(n, dtype=np.float32)
    a, b = int((spike_at - 6) / grid), int((spike_at + 6) / grid)
    score[a:b] = 1.0
    spikes[a:b] = 1.0
    words[a:b] = 1.0
    return Signals(
        grid=grid, duration=duration,
        loud=score, spikes=spikes, speech=np.zeros(n, dtype=np.float32),
        motion=score, cuts=score, faces=score, words=words,
        density=score, score=score,
    )


def test_find_clips_covers_hotspot():
    sig = _signals()
    clips = find_clips(sig, min_len=30, max_len=60, max_clips=3)
    assert clips, "должен найтись хотя бы один клип"
    assert any(c.start <= 150 <= c.end for c in clips)
    for c in clips:
        assert 29.0 <= c.duration <= 61.0
    # клипы не должны пересекаться
    ordered = sorted(clips, key=lambda c: c.start)
    for left, right in zip(ordered, ordered[1:]):
        assert left.end <= right.start + 1e-6


def test_find_clips_respects_count_and_duration():
    sig = _signals(duration=600, spike_at=300)
    clips = find_clips(sig, min_len=30, max_len=40, max_clips=2)
    assert len(clips) == 2


def test_find_clips_short_video_raises():
    sig = _signals(duration=20, spike_at=10)
    with pytest.raises(ValueError):
        find_clips(sig, min_len=30, max_len=60)


def test_snap_to_silence_moves_inside_pause():
    grid, duration = 0.5, 100.0
    n = int(duration / grid)
    speech = np.ones(n, dtype=np.float32)
    speech[int(40 / grid):int(43 / grid)] = 0.0   # пауза 40..43
    sig = Signals(
        grid=grid, duration=duration, loud=np.zeros(n, dtype=np.float32),
        spikes=np.zeros(n, dtype=np.float32), speech=speech,
        motion=np.zeros(n, dtype=np.float32), cuts=np.zeros(n, dtype=np.float32),
        faces=np.zeros(n, dtype=np.float32), words=np.zeros(n, dtype=np.float32),
        density=np.zeros(n, dtype=np.float32), score=np.zeros(n, dtype=np.float32),
    )
    start, end = snap_to_silence(41.4, 70.0, sig)
    assert 40.0 <= start <= 41.5
    assert end >= 70.0


def test_build_signals_shapes():
    class A:
        hop = 0.25
        rms_db = np.linspace(-50, -10, 400)
        flux = np.zeros(400)
        speech = np.ones(400)

    class V:
        hop = 1 / 3
        motion = np.zeros(90)
        scene = np.zeros(90)
        face_rate = np.zeros(90)
        face = None

    tr = Transcript()
    tr.words = [(1.0, 1.5, "вау"), (2.0, 2.4, "жесть")]
    sig = build_signals(A(), V(), tr, duration=100.0)
    assert len(sig.score) == 200
    assert 0.0 <= sig.score.min() <= sig.score.max() <= 1.0


# ---------------------------------------------------------------- субтитры

def _transcript():
    tr = Transcript(language="ru")
    tr.words = [
        (0.2, 0.5, "Привет,"), (0.5, 0.8, "это"), (0.8, 1.4, "тест!"),
        (1.6, 2.0, "Второе"), (2.0, 2.6, "предложение"),
    ]
    tr.segments = [(0.2, 1.4, "Привет, это тест!"), (1.6, 2.6, "Второе предложение")]
    return tr


def test_build_ass_creates_karaoke(tmp_path):
    out = tmp_path / "subs.ass"
    path = build_ass(_transcript(), duration=3.0, out_path=str(out), style=CaptionStyle())
    assert path and os.path.exists(path)
    text = out.read_text(encoding="utf-8")
    assert "[Events]" in text and "Dialogue:" in text
    assert "\\c&H0000D7FF" in text           # подсветка активного слова
    assert "PlayResX: 1080" in text and "PlayResY: 1920" in text


def test_build_ass_returns_none_without_speech(tmp_path):
    out = tmp_path / "empty.ass"
    assert build_ass(Transcript(), duration=10, out_path=str(out)) is None


def test_caption_events_do_not_overlap_next_chunk(tmp_path):
    tr = Transcript()
    # два «предложения» с паузой 1 c между ними -> две карточки
    tr.words = [(0.0, 0.4, "раз"), (0.4, 0.8, "два"), (2.0, 2.4, "три")]
    out = tmp_path / "s.ass"
    build_ass(tr, duration=3.0, out_path=str(out))
    lines = [l for l in out.read_text().splitlines() if l.startswith("Dialogue:")]
    assert len(lines) >= 2
    # у событий первой карточки конец не должен заходить на карточку 2 (2.0 c = 0:00:02.00)
    first = [l for l in lines if "раз" in l]
    for line in first:
        end = line.split(",")[2]
        assert end <= "0:00:02.00"


# ---------------------------------------------------------------- сборка кадра

def _info(w=1920, h=1080):
    return MediaInfo(path="x.mp4", duration=120, width=w, height=h, fps=30, has_audio=True)


def test_cam_crop_rect_is_square_and_inside_frame():
    face = FaceTrack(box=(1700, 700, 180, 180))
    rect = cam_crop_rect(face, _info())
    assert rect is not None
    x, y, w, h = rect
    assert w == h
    assert 0 <= x and x + w <= 1920
    assert 0 <= y and y + h <= 1080
    # вокруг лица должен быть запас (кроп больше самого лица)
    assert w > 180 * 1.5


def test_cam_crop_rect_none_without_face():
    assert cam_crop_rect(None, _info()) is None


def test_build_command_has_vertical_pipeline(tmp_path):
    face = FaceTrack(box=(1600, 700, 180, 180))
    layout = Layout()
    cmd = build_command(
        "in.mp4", str(tmp_path / "out.mp4"), 10.0, 45.0, _info(), layout,
        face=face, ass_path=str(tmp_path / "s.ass"),
    )
    joined = " ".join(cmd)
    assert "scale=1080:1920" in joined
    assert "crop=1080:1920" in joined
    assert "boxblur" in joined
    assert "subtitles=filename=" in joined
    assert "-c:v libx264" in joined
    # фейскам ставится в правый нижний угол с отступом
    x, y = layout.cam_pos
    assert f"overlay={x}:{y}" in joined
    assert x > layout.width / 2 and y > layout.height / 2


def test_build_command_without_facecam_or_subs(tmp_path):
    cmd = build_command("in.mp4", str(tmp_path / "o.mp4"), 0, 10, _info(), Layout(),
                        face=None, ass_path=None)
    joined = " ".join(cmd)
    assert "split=2" in joined and "cam" not in joined.lower().replace("camera", "")
    assert "subtitles" not in joined


def test_build_command_custom_corner(tmp_path):
    face = FaceTrack(box=(100, 700, 180, 180))
    layout = Layout(cam_corner="bl")
    cmd = " ".join(build_command("in.mp4", str(tmp_path / "o.mp4"), 0, 10, _info(), layout, face=face))
    x, y = layout.cam_pos
    assert x == layout.cam_margin
    assert f"overlay={x}:{y}" in cmd
