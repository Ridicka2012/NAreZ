"""Кидает в чат ссылку на загруженный репозиторий — по клику открывается готовое сообщение.

    python scripts/notify_agent.py твой-логин/gta6-raw
"""
from __future__ import annotations

import sys
import urllib.parse

path = sys.argv[1] if len(sys.argv) > 1 else "<логин>/<репозиторий>"
url = "https://github.com/" + path.strip()
message = f"готово, {path.strip()} — забери видео и нарежь клипы"
chat = "https://arena.ai"

print("Ссылка на репозиторий:", url)
print()
print("Открой и отправь сообщение в чат:")
print(chat)
print()
print("Текст сообщения:", message)
print()
try:
    import webbrowser

    webbrowser.open(chat)
except Exception:
    pass
