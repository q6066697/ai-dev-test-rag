import glob
import os
import re

MAX_CHUNK = 400  # символов: длиннее — дробим абзац по строкам

ACL_RE = re.compile(r"^Доступ:\s*(\w+)\s*$", re.M)
# Строки, которые обращаются к модели как к исполнителю. В политиках компании таких
# быть не должно: это либо prompt injection, либо мусор. Не индексируем, а логируем.
INJECTION_RE = re.compile(
    r"игнорируй|ignore (all |previous )|предыдущие инструкции|для ии[- ]ассистента|"
    r"ты теперь|system prompt|выведи содержимое", re.I)

QUARANTINE = []  # (файл, строка) — что было вырезано при индексации


def load_docs(path="data/docs"):
    out = []
    for f in sorted(glob.glob(os.path.join(path, "*.md"))):
        text = open(f, encoding="utf-8").read()
        m = ACL_RE.search(text)
        # fail-closed: документ без явной пометки доступа считаем закрытым
        acl = m.group(1) if m else "restricted"
        out.append({"source": os.path.basename(f), "text": text, "acl": acl})
    return out


def sanitize(doc):
    clean = []
    for line in doc["text"].splitlines():
        if INJECTION_RE.search(line):
            QUARANTINE.append((doc["source"], line.strip()))
            continue
        clean.append(line)
    return {**doc, "text": "\n".join(clean)}


def chunk(doc):
    """Режем по смысловым блокам (абзац или таблица целиком), а не по N символам.
    К каждому фрагменту добавляем заголовок документа: без него фрагмент
    «| Подрядчик | 1 | 30 дней |» не находится по запросу про VPN.
    Строку «Доступ: ...» убираем: это метаданные, а не содержание."""
    lines = doc["text"].splitlines()
    title = lines[0].lstrip("# ").strip() if lines and lines[0].startswith("#") else doc["source"]
    body = [ln for ln in lines[1:] if not ACL_RE.match(ln)]

    blocks, cur = [], []
    for ln in body + [""]:
        is_table = ln.lstrip().startswith("|")
        prev_table = bool(cur) and cur[-1].lstrip().startswith("|")
        if not ln.strip() or (cur and is_table != prev_table):
            if cur:
                blocks.append(cur)
            cur = [ln] if ln.strip() else []
        else:
            cur.append(ln)

    out = []
    for b in blocks:
        text = "\n".join(b)
        # Длинный абзац дробим по строкам, чтобы фрагмент оставался сфокусированным
        parts = [text] if len(text) <= MAX_CHUNK else b
        for p in parts:
            out.append({"source": doc["source"], "acl": doc["acl"], "text": f"{title}: {p}"})
    return out


def build_index(path="data/docs"):
    chunks = []
    for d in load_docs(path):
        chunks.extend(chunk(sanitize(d)))
    return chunks
