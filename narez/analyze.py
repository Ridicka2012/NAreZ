"""Анализ видео: звук, движение, лица, речь.

Все признаки считаются по сетке времени, чтобы потом склеивать их в оценку
«интересности» окна (см. select.py).
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field

import numpy as np

from .media import MediaInfo, iter_frames, probe
from .util import log


# ---------------------------------------------------------------- звук

@dataclass
class AudioFeatures:
    hop: float
    rms_db: np.ndarray          # громкость в дБFS
    flux: np.ndarray            # резкие изменения громкости (смех, крики, удары)
    speech: np.ndarray          # 1 там, где есть речь/звук, 0 — тишина

    @property
    def duration(self) -> float:
        return len(self.rms_db) * self.hop


def decode_audio(path: str, sample_rate: int = 16000, start: float | None = None,
                 duration: float | None = None) -> np.ndarray:
    """Декодирует звук в моно float32 через ffmpeg-пайп."""
    from .media import ffmpeg

    cmd = [ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin"]
    if start is not None:
        cmd += ["-ss", f"{max(0.0, start):.3f}"]
    cmd += ["-i", path]
    if duration is not None:
        cmd += ["-t", f"{max(0.05, duration):.3f}"]
    cmd += ["-vn", "-sn", "-dn", "-ac", "1", "-ar", str(sample_rate),
            "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg не смог декодировать звук: {proc.stderr.decode('utf-8', 'replace')[-500:]}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)


def audio_features(audio: np.ndarray, sample_rate: int = 16000, hop: float = 0.25) -> AudioFeatures:
    """RMS / всплески / признак речи по окнам hop секунд."""
    win = max(1, int(round(hop * sample_rate)))
    n = max(1, len(audio) // win)
    if len(audio) == 0:
        return AudioFeatures(hop, np.zeros(0), np.zeros(0), np.zeros(0))
    trimmed = audio[: n * win].reshape(n, win).astype(np.float32)

    rms = np.sqrt(np.mean(trimmed ** 2, axis=1) + 1e-12)
    rms_db = 20 * np.log10(np.maximum(rms, 1e-6))
    rms_db = np.clip(rms_db, -70.0, 0.0)

    # Сглаженная громкость -> всплески (положительные производные)
    kernel = np.ones(3, dtype=np.float32) / 3.0
    smooth = np.convolve(rms_db, kernel, mode="same")
    diff = np.diff(smooth, prepend=smooth[0])
    flux = np.maximum(diff, 0.0)
    if flux.size:
        scale = np.percentile(flux, 95) + 1e-6
        flux = np.clip(flux / scale, 0.0, 1.0)

    # Простая детекция активности: порог = тишина + запас
    noise_floor = np.percentile(rms_db, 15)
    threshold = max(noise_floor + 9.0, -48.0)
    speech = (rms_db > threshold).astype(np.float32)

    return AudioFeatures(hop=hop, rms_db=rms_db, flux=flux, speech=speech)


# ---------------------------------------------------------------- видео

@dataclass
class FaceTrack:
    """Найденный «стример»: где он находится в кадре и насколько стабильно."""
    box: tuple[int, int, int, int]        # x, y, w, h в пикселях исходника
    corner: str = "bl"                    # bl / br / tl / tr / center
    confidence: float = 0.0               # доля кадров с найденным лицом
    movement: float = 0.0                 # среднее смещение бокса (доля кадра)
    samples: list = field(default_factory=list)


@dataclass
class VideoFeatures:
    hop: float
    motion: np.ndarray
    scene: np.ndarray
    face_rate: np.ndarray
    face: FaceTrack | None = None

    @property
    def duration(self) -> float:
        return len(self.motion) * self.hop


def _cascades() -> list:
    """Каскады Хаара: лобовой (два варианта) — ищем лицо анфас."""
    import cv2

    names = ["haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"]
    out = []
    for name in names:
        path = os.path.join(cv2.data.haarcascades, name)
        clf = cv2.CascadeClassifier(path)
        if not clf.empty():
            out.append(clf)
    if not out:
        raise RuntimeError("не удалось загрузить каскады Хаара для поиска лиц")
    return out


def detect_faces(frames_iter, src_w: int, src_h: int, sample_width: int) -> list[tuple[float, tuple[int, int, int, int] | None]]:
    """Ищет лицо на каждом кадре генератора. Возвращает [(время, бокс в px исходника)]."""
    import cv2

    clfs = _cascades()
    scale = src_w / float(sample_width)
    out = []
    for t, frame in frames_iter:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = []
        for clf in clfs:
            found = clf.detectMultiScale(gray, scaleFactor=1.07, minNeighbors=5, minSize=(18, 18))
            if len(found):
                faces = list(found)
                break
        if len(faces) == 0:
            out.append((t, None))
            continue
        # Самое крупное/уверенное лицо
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        out.append((t, (int(x * scale), int(y * scale), int(w * scale), int(h * scale))))
    return out


def _corner_of(cx: float, cy: float, w: int, h: int) -> str:
    hx = 0.30 * w
    hy = 0.30 * h
    vertical = "t" if cy < h / 2 else "b"
    horizontal = "l" if cx < w / 2 else "r"
    if abs(cx - w / 2) < hx / 2 and abs(cy - h / 2) < hy / 2:
        return "center"
    return vertical + horizontal


def video_features(path: str, info: MediaInfo | None = None, fps: float | None = None,
                   sample_width: int = 360, detect_face: bool = True) -> VideoFeatures:
    """Движение/смены сцен по прореженным кадрам + трек лица."""
    info = info or probe(path)
    if fps is None:
        # длинные видео анализируем реже — иначе слишком долго
        fps = 3.0 if info.duration <= 900 else 2.0
    motion, scene, face_rate = [], [], []
    prev = None
    face_samples = []

    for t, frame in iter_frames(path, fps_sample=fps, width=sample_width, info=info):
        small = frame.astype(np.int16)
        if prev is None:
            motion.append(0.0)
            scene.append(0.0)
        else:
            diff = np.abs(small - prev)
            motion.append(float(np.mean(diff)) / 255.0)
            scene.append(float(np.mean(np.max(diff, axis=2) > 40)))
        prev = small
        face_rate.append(0.0)

    if detect_face and len(motion) > 0:
        log("ищу лицо стримера в кадре (может занять время)", "step")
        face_width = 480
        # На длинных видео не сканируем каждый кадр: хватает ~400 точек по всему таймлайну
        face_fps = min(1.0, fps, max(0.05, 400.0 / max(1.0, info.duration)))
        face_iter = ((t, f) for t, f in iter_frames(path, fps_sample=face_fps, width=face_width, info=info))
        try:
            samples = detect_faces(face_iter, info.width, info.height, face_width)
        except Exception as exc:  # анализ лица не критичен
            log(f"поиск лица не удался: {exc}", "warn")
            samples = []
        found = [(t, b) for t, b in samples if b]
        if found and len(found) >= max(3, 0.15 * len(samples)):
            boxes = np.array([b for _, b in found], dtype=np.float32)
            cx = boxes[:, 0] + boxes[:, 2] / 2
            cy = boxes[:, 1] + boxes[:, 3] / 2
            med_w = float(np.median(boxes[:, 2]))
            med_h = float(np.median(boxes[:, 3]))
            # Стабильность: медианное отклонение центра относительно размера кадра
            movement = float((np.median(np.abs(cx - np.median(cx))) + np.median(np.abs(cy - np.median(cy))))
                             / max(1.0, info.width))
            track = FaceTrack(
                box=(int(np.median(boxes[:, 0])), int(np.median(boxes[:, 1])), int(med_w), int(med_h)),
                corner=_corner_of(float(np.median(cx)), float(np.median(cy)), info.width, info.height),
                confidence=len(found) / len(samples),
                movement=movement,
                samples=samples,
            )
            for t, b in samples:
                idx = int(round(t * fps))
                if 0 <= idx < len(face_rate):
                    face_rate[idx] = 1.0 if b else 0.0
            face = track
        else:
            face = None
            if samples:
                log("лицо в кадре не найдено — ролик будет без фейскама", "warn")
    else:
        face = None

    hop = 1.0 / fps
    return VideoFeatures(
        hop=hop,
        motion=np.array(motion, dtype=np.float32),
        scene=np.array(scene, dtype=np.float32),
        face_rate=np.array(face_rate, dtype=np.float32),
        face=face,
    )


# ---------------------------------------------------------------- речь

@dataclass
class Transcript:
    language: str = ""
    words: list = field(default_factory=list)   # [(start, end, word)]
    segments: list = field(default_factory=list)  # [(start, end, text)]

    def available(self) -> bool:
        return bool(self.words or self.segments)

    def text_between(self, start: float, end: float) -> str:
        parts = [w[2] for w in self.words if w[1] > start and w[0] < end]
        if parts:
            return " ".join(parts)
        return " ".join(s[2] for s in self.segments if s[1] > start and s[0] < end)

    def words_between(self, start: float, end: float) -> list:
        if self.words:
            return [w for w in self.words if w[1] > start and w[0] < end]
        out = []
        for s, e, txt in self.segments:
            if e <= start or s >= end:
                continue
            toks = txt.split()
            if not toks:
                continue
            step = (e - s) / len(toks)
            for i, tok in enumerate(toks):
                out.append((s + i * step, s + (i + 1) * step, tok))
        return out


def transcribe(path: str, model: str | None = None, language: str | None = None,
               start: float | None = None, duration: float | None = None,
               log_progress=None) -> Transcript:
    """Распознаёт речь через faster-whisper (если установлен)."""
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:  # pragma: no cover - зависит от окружения
        log(f"faster-whisper недоступен ({exc}) — субтитры будут без текста", "warn")
        return Transcript()

    model_name = model or os.environ.get("NAREZ_WHISPER_MODEL") or "small"
    try:
        whisper = WhisperModel(model_name, device="cpu", compute_type="int8")
    except Exception as exc:
        log(f"не удалось загрузить модель распознавания {model_name!r}: {exc}", "warn")
        return Transcript()

    audio = None
    if start is not None or duration is not None:
        import tempfile

        from .media import cut_audio

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        try:
            cut_audio(path, tmp.name, start or 0.0, duration or probe(path).duration - (start or 0.0))
            audio = tmp.name
        except Exception:
            audio = None

    segments, info = whisper.transcribe(
        audio or path,
        language=language,
        vad_filter=False,
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    tr = Transcript(language=getattr(info, "language", language or ""))
    offset = start or 0.0
    for seg in segments:
        if log_progress:
            log_progress(seg.end + offset)
        words = getattr(seg, "words", None) or []
        for w in words:
            token = (w.word or "").strip()
            if token:
                tr.words.append((w.start + offset, w.end + offset, token))
        tr.segments.append((seg.start + offset, seg.end + offset, seg.text.strip()))

    if audio:
        try:
            os.unlink(audio)
        except Exception:
            pass
    log(f"распознано {len(tr.words)} слов (язык: {tr.language or '?'})", "ok")
    return tr
