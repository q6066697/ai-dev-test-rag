import glob, os

CHUNK_SIZE = 200  # символов


def load_docs(path="data/docs"):
    out = []
    for f in sorted(glob.glob(os.path.join(path, "*.md"))):
        text = open(f, encoding="utf-8").read()
        acl = "hr_only" if "Доступ: hr_only" in text else "public"
        out.append({"source": os.path.basename(f), "text": text, "acl": acl})
    return out


def chunk(doc):
    t = doc["text"]
    return [
        {"source": doc["source"], "acl": doc["acl"], "text": t[i:i + CHUNK_SIZE]}
        for i in range(0, len(t), CHUNK_SIZE)
    ]


def build_index(path="data/docs"):
    chunks = []
    for d in load_docs(path):
        chunks.extend(chunk(d))
    return chunks
