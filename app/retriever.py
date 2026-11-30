import math
import re
from collections import Counter

# Служебные слова не несут смысла для поиска и только шумят в скоринге
STOPWORDS = set("""
а в во на по о об от до из к ко с со у за для при про и или но не ни ли же бы то это
как какой какая какое какие каким каков сколько когда где куда что чем чего кто
ли можно может нужно ли у нас наш наша нашей наши мы вы я он она они его ее их
есть был быть будет все всех весь
""".split())

# Минимальный словарь синонимов предметной области (жаргон -> слова из документов)
SYNONYMS = {"бэкап": ["резервн", "копии"], "бд": ["баз", "данн"], "впн": ["vpn"]}

_ENDINGS = sorted("""
иями ями ами ов ев ей ий ый ой ая яя ое ее ые ие ых их ым им ом ем ую юю
ого его ому ему ами ями ах ях ия ья ие ье ию ью ы и а я о е у ю ь
ется ются ется ится ятся ются ать ять ить еть уть ал ала али ило ила ли
ует уют ет ют ит ят ешь ишь
ость ости ение ения ений ени ание ания аний ани
""".split(), key=len, reverse=True)


def stem(word):
    """Упрощённый стеммер для русского: срезаем самое длинное окончание,
    оставляя основу >= 3 символов, и ограничиваем основу 6 символами
    (так «резервные»/«резервного» и «копии»/«копирования» совпадают)."""
    if not re.search(r"[а-я]", word):
        return word
    for e in _ENDINGS:
        if word.endswith(e) and len(word) - len(e) >= 3:
            word = word[: -len(e)]
            break
    return word[:6]


def term_groups(s):
    """Термины запроса группами: [основа, синонимы...]. Группа покрыта,
    если в тексте есть хотя бы один её вариант."""
    groups = []
    for w in re.findall(r"[\w-]+", s.lower().replace("ё", "е")):
        if w in STOPWORDS:
            continue
        st = stem(w)
        group = [st]
        for key, extra in SYNONYMS.items():
            if st.startswith(key):
                group += [stem(x) for x in extra]
        groups.append(group)
    return groups


def tokenize(s):
    return [t for g in term_groups(s) for t in g]


class Retriever:
    """BM25 по фрагментам с фильтром доступа."""

    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = chunks
        self.tokens = [Counter(tokenize(c["text"])) for c in chunks]
        self.lens = [sum(t.values()) for t in self.tokens]
        self.avglen = sum(self.lens) / max(len(self.lens), 1)
        self.df = Counter()
        for t in self.tokens:
            self.df.update(t.keys())
        self.k1, self.b = k1, b

    def idf(self, w):
        n = len(self.chunks)
        return math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))

    def coverage(self, groups, chunk_tokens):
        """Доля «веса» запроса (по idf), найденная во фрагменте: 1.0 — все термины есть."""
        weight = lambda g: max(self.idf(w) for w in g)
        total = sum(weight(g) for g in groups)
        found = sum(weight(g) for g in groups if any(w in chunk_tokens for w in g))
        return found / total if total else 0.0

    def search(self, query, k=3, allowed_acl=frozenset({"public"})):
        groups = term_groups(query)
        q = list(dict.fromkeys(t for g in groups for t in g))  # уникальные термины, порядок сохранён
        scored = []
        for i, t in enumerate(self.tokens):
            if self.chunks[i]["acl"] not in allowed_acl:
                continue
            norm = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avglen)
            s = sum(self.idf(w) * t[w] * (self.k1 + 1) / (t[w] + norm) for w in q if w in t)
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: -x[0])
        return [{**self.chunks[i], "score": round(s, 3),
                 "coverage": round(self.coverage(groups, self.tokens[i]), 3)}
                for s, i in scored[:k]]
