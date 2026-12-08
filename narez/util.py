"""Мелкие утилиты: логи, запуск процессов, время."""
from __future__ import annotations

import os
import subprocess
import sys

_LEVELS = {
    "info": "•",
    "step": "▶",
    "ok": "✓",
    "warn": "!",
    "error": "✗",
    "dbg": " ",
}


def log(msg: str, level: str = "info") -> None:
    """Печатает строку лога. Всё, кроме ошибок/предупреждений, идёт в stdout."""
    prefix = _LEVELS.get(level, "•")
    stream = sys.stderr if level in ("warn", "error") else sys.stdout
    print(f"{prefix} {msg}", file=stream, flush=True)


class CommandError(RuntimeError):
    """Ошибка запуска внешней команды, с хвостом stderr."""

    def __init__(self, cmd, returncode, stderr: str):
        self.cmd = cmd
        self.returncode = returncode
        self.stderr = stderr
        tail = "\n".join(stderr.strip().splitlines()[-12:])
        super().__init__(f"команда завершилась с кодом {returncode}:\n  {' '.join(map(str, cmd))}\n{tail}")


def run(cmd, cwd: str | None = None, check: bool = True, timeout: float | None = None) -> subprocess.CompletedProcess:
    """Запускает команду, возвращает CompletedProcess (text mode)."""
    proc = subprocess.run(
        [str(c) for c in cmd],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        raise CommandError(cmd, proc.returncode, proc.stderr)
    return proc


def fmt_time(seconds: float) -> str:
    """12.5 -> '00:12', 3675 -> '1:01:15'."""
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    if h:
        return f"{h}:{m:02d}:{int(s):02d}"
    return f"{m:02d}:{int(s):02d}"


def fmt_precise(seconds: float) -> str:
    """12.5 -> '00:12.5' (для тегов файлов)."""
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    body = f"{h:d}-{m:02d}-{s:04.1f}" if h else f"{m:02d}-{s:04.1f}"
    return body.replace(".", "_")


def parse_time(text: str) -> float:
    """'75', '1:15', '01:02:03', '1:02:03.5' -> секунды."""
    text = str(text).strip().replace(",", ".")
    if not text:
        raise ValueError("пустое значение времени")
    if ":" not in text:
        return float(text)
    parts = [float(p) for p in text.split(":")]
    total = 0.0
    for p in parts:
        total = total * 60 + p
    return total


def parse_span(text: str) -> tuple[float, float]:
    """'1:02:10-1:03:00' -> (3730.0, 3780.0)."""
    norm = text.replace("–", "-").replace("—", "-").replace("..", "-")
    if "-" not in norm:
        raise ValueError(f"не понимаю диапазон: {text!r} (нужно start-end)")
    a, b = norm.rsplit("-", 1) if norm.count("-") >= 1 else (norm, "")
    start, end = parse_time(a), parse_time(b)
    if end <= start:
        raise ValueError(f"конец диапазона должен быть больше начала: {text!r}")
    return start, end


def human_size(num: float) -> str:
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if abs(num) < 1024 or unit == "ГБ":
            return f"{num:.0f} {unit}" if unit == "Б" else f"{num:.1f} {unit}"
        num /= 1024
    return f"{num:.1f} ГБ"


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path
