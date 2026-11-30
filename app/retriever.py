import math, re
from collections import Counter


def tokenize(s):
    return re.findall(r"\w+", s)


class Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.tokens = [Counter(tokenize(c["text"])) for c in chunks]
        self.df = Counter()
        for t in self.tokens:
            self.df.update(t.keys())

    def search(self, query, k=10, allowed_acl=frozenset({"public"})):
        q = tokenize(query)
        n = len(self.chunks)
        scored = []
        for i, t in enumerate(self.tokens):
            if self.chunks[i]["acl"] not in allowed_acl:
                continue
            s = sum(t[w] * math.log(1 + n / (1 + self.df[w])) for w in q if w in t)
            if s > 0:
                scored.append((s, self.chunks[i]))
        scored.sort(key=lambda x: -x[0])
        return [c for _, c in scored[:k]]
