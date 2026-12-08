"""Поиск «интересных» моментов и нарезка на клипы нужной длины."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .analyze import AudioFeatures, Transcript, VideoFeatures
from .util import log


# Слова, которые часто accompany смешные/яркие моменты (простые эвристики)
HYPE_WORDS = {
    "ха", "хаха", "хахаха", "ахах", "ахаха", "лол", "омг", "вау", "wow", "lol", "haha",
    "жесть", "жестко", "жестка", "капец", "пиздец", "пипец", "офигеть", "офигенно", "охренеть",
    "нихрена", "нихуя", "черт", "чёрт", "блядь", "блин", "господи", "святой", "бря",
    "no", "yes", "omg", "what", "ну", "стоп", "стой", "хватит", "да", "нет", "кринж",
    "clutch", "имба", "ноль", "gg", "хорош", "красава", "база", "rip", "ф", "вот", "это",
}
HYPE_STEMS = ("хах", "ахах", "лол", "охрен", "офиг", "фиг", "капец", "бля", "пизд", "нифиг")


def _hype_score(token: str) -> float:
    t = token.lower().strip(".,!?…—-—»«\"'()[]:;")
    if not t:
        return 0.0
    if t in HYPE_WORDS:
        return 1.0
    for stem in HYPE_STEMS:
        if t.startswith(stem):
            return 1.0
    if t.endswith("!") or t.endswith("?"):
        return 0.4
    if len(t) >= 4 and t[-1] in "!?":
        return 0.4
    return 0.0


@dataclass
class Signals:
    """Все признаки, приведённые к общей сетке (шаг grid секунд)."""
    grid: float
    duration: float
    loud: np.ndarray        # громкость 0..1
    spikes: np.ndarray      # резкие звуки 0..1
    speech: np.ndarray      # наличие речи 0..1
    motion: np.ndarray      # движение в кадре 0..1
    cuts: np.ndarray        # смены сцены 0..1
    faces: np.ndarray       # лицо в кадре 0..1
    words: np.ndarray       # «яркие» слова 0..1
    density: np.ndarray     # плотность речи 0..1
    score: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def n(self) -> int:
        return int(math.ceil(self.duration / self.grid))


def _resample(arr: np.ndarray, hop: float, grid: float, n: int) -> np.ndarray:
    """Пересэмплирует признак с шагом hop на сетку grid длины n."""
    if arr is None or len(arr) == 0:
        return np.zeros(n, dtype=np.float32)
    idx = np.minimum((np.arange(n) * grid / hop).astype(int), len(arr) - 1)
    return arr[idx].astype(np.float32)


def _box_smooth(arr: np.ndarray, window: int) -> np.ndarray:
    window = max(1, int(window))
    if window == 1 or arr.size == 0:
        return arr
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(arr, kernel, mode="same")


def _normalize(arr: np.ndarray, p_low: float = 5, p_high: float = 95) -> np.ndarray:
    if arr.size == 0:
        return arr
    lo = float(np.percentile(arr, p_low))
    hi = float(np.percentile(arr, p_high))
    if hi - lo < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def build_signals(audio: AudioFeatures | None, video: VideoFeatures | None,
                  transcript: Transcript | None, duration: float, grid: float = 0.5) -> Signals:
    n = max(1, int(math.ceil(duration / grid)))

    if audio is not None and len(audio.rms_db):
        loud = _normalize(_resample(audio.rms_db, audio.hop, grid, n))
        spikes = _normalize(_resample(audio.flux, audio.hop, grid, n), 60, 99)
        speech = _resample(audio.speech, audio.hop, grid, n)
    else:
        loud = np.zeros(n, dtype=np.float32)
        spikes = np.zeros(n, dtype=np.float32)
        speech = np.zeros(n, dtype=np.float32)

    if video is not None and len(video.motion):
        motion = _normalize(_resample(video.motion, video.hop, grid, n))
        cuts = _normalize(_resample(video.scene, video.hop, grid, n), 50, 99)
        faces = _resample(video.face_rate, video.hop, grid, n)
    else:
        motion = np.zeros(n, dtype=np.float32)
        cuts = np.zeros(n, dtype=np.float32)
        faces = np.zeros(n, dtype=np.float32)

    words = np.zeros(n, dtype=np.float32)
    density = np.zeros(n, dtype=np.float32)
    if transcript is not None and transcript.available():
        for start, end, token in transcript.words_between(0.0, duration) if transcript.words else _segments_as_words(transcript, duration):
            a = max(0, int(start / grid))
            b = min(n - 1, int(max(end, start + 0.05) / grid))
            weight = _hype_score(token)
            density[a:b + 1] += 1.0
            if weight:
                words[a:b + 1] += weight
        density = _normalize(np.minimum(density, 4.0), 5, 95)

    # Итоговая «интересность»: всплески звука + яркие слова + движение/сцены
    base = (
        0.34 * spikes
        + 0.26 * words
        + 0.14 * loud
        + 0.12 * motion
        + 0.08 * cuts
        + 0.06 * density
    )
    # Смех/яркая речь почти всегда идут вместе с громкостью и словами
    base = base + 0.15 * (spikes * np.maximum(words, density))
    if video is not None and video.face is not None:
        base = base + 0.03 * faces  # не даём тишине без лица перевешивать

    score = _box_smooth(base, max(1, int(round(1.5 / grid))))
    score = _normalize(score, 1, 99)

    return Signals(
        grid=grid, duration=duration,
        loud=loud, spikes=spikes, speech=speech, motion=motion, cuts=cuts,
        faces=faces, words=words, density=density, score=score,
    )


def _segments_as_words(transcript: Transcript, duration: float):
    out = []
    for s, e, text in transcript.segments:
        toks = text.split()
        if not toks:
            continue
        step = (e - s) / len(toks)
        for i, tok in enumerate(toks):
            out.append((s + i * step, s + (i + 1) * step, tok))
    return out


@dataclass
class Clip:
    start: float
    end: float
    score: float
    reason: str = ""
    title: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start


def _clip_reason(sig: Signals, start: float, end: float) -> str:
    a = max(0, int(start / sig.grid))
    b = min(len(sig.score), int(end / sig.grid))
    if b <= a:
        return "яркий момент"
    parts = []
    if float(np.mean(sig.spikes[a:b])) > 0.45:
        parts.append("всплеск звука")
    if float(np.mean(sig.words[a:b])) > 0.25:
        parts.append("яркая речь")
    if float(np.mean(sig.motion[a:b])) > 0.5:
        parts.append("активное движение")
    if float(np.mean(sig.cuts[a:b])) > 0.4:
        parts.append("смена сцен")
    return ", ".join(parts) or "яркий момент"


def snap_to_silence(start: float, end: float, sig: Signals, window: float = 1.2) -> tuple[float, float]:
    """Сдвигает границы клипа к ближайшей паузе в речи (чтобы не резать слово)."""
    if sig.speech.size == 0:
        return start, end
    g = sig.grid
    min_len = min(2.0, sig.duration)

    def quiet_near(t: float, direction: int) -> float:
        best = t
        for step in np.arange(0, window + 1e-6, g):
            cand = t + direction * step
            if cand < 0 or cand > sig.duration:
                break
            idx = min(len(sig.speech) - 1, int(cand / g))
            if sig.speech[idx] < 0.5:
                return max(0.0, min(sig.duration, cand))
            best = cand
        return max(0.0, min(sig.duration, best))

    new_start = quiet_near(start, -1)
    new_end = quiet_near(end, +1)
    if new_end - new_start < min_len:
        return start, end
    return new_start, new_end


def find_clips(sig: Signals, min_len: float = 30.0, max_len: float = 120.0,
               target_len: float = 60.0, max_clips: int = 10,
               min_gap: float = 8.0) -> list[Clip]:
    """Жадно выбирает непересекающиеся окна с максимальной средней «интересностью»."""
    if sig.duration < min_len:
        raise ValueError(f"видео короче минимальной длины клипа ({sig.duration:.0f} < {min_len:.0f} сек)")

    grid = sig.grid
    prefix = np.concatenate([[0.0], np.cumsum(sig.score)])

    def mean_score(a: float, b: float) -> float:
        i = int(max(0, a) / grid)
        j = int(min(len(prefix) - 1, math.ceil(b / grid)))
        if j <= i:
            return 0.0
        return float(prefix[j] - prefix[i]) / (j - i)

    # Кандидаты: по несколько длин на каждую стартовую точку
    lengths = sorted({round(v, 1) for v in np.linspace(min_len, max_len, 7)} | {round(target_len, 1)})
    step = max(1.0, grid)
    candidates: list[Clip] = []
    t = 0.0
    while t + min_len <= sig.duration + 1e-6:
        for length in lengths:
            length = min(length, sig.duration - t)
            if length < min_len:
                continue
            sc = mean_score(t, t + length)
            # Подлиннее — чуть дешевле по очкам за единицу, иначе всегда выбирается min_len
            sc *= 0.92 + 0.08 * (min(length, max_len) / max_len)
            candidates.append(Clip(t, t + length, sc))
        t += step

    # Разбираем кандидатов по убыванию «интересности», не давая клипам пересекаться
    def pick_all(gap: float) -> list[Clip]:
        picked: list[Clip] = []
        for cand in candidates:
            if len(picked) >= max_clips:
                break
            if any(cand.start < c.end + gap and c.start < cand.end + gap for c in picked):
                continue
            picked.append(cand)
        return picked

    candidates.sort(key=lambda c: c.score, reverse=True)
    chosen = pick_all(min_gap)
    for gap in (4.0, 2.0, 0.5):
        if len(chosen) >= max_clips:
            break
        chosen = pick_all(gap)

    for cand in chosen:
        cand.start, cand.end = snap_to_silence(cand.start, cand.end, sig)
        cand.reason = _clip_reason(sig, cand.start, cand.end)
    chosen.sort(key=lambda c: c.start)
    if not chosen:
        log("ничего не выбрали — беру просто начало видео", "warn")
        chosen = [Clip(0.0, min(min_len, sig.duration), 0.0, "начало видео")]
    return chosen
