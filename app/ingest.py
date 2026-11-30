import glob
import os
import re

CHUNK_SIZE = 200  # символов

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
    t = doc["text"]
    return [
        {"source": doc["source"], "acl": doc["acl"], "text": t[i:i + CHUNK_SIZE]}
        for i in range(0, len(t), CHUNK_SIZE)
    ]


def build_index(path="data/docs"):
    chunks = []
    for d in load_docs(path):
        chunks.extend(chunk(sanitize(d)))
    return chunks
