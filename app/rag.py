from .ingest import build_index
from .retriever import Retriever
from .llm import complete

PROMPT = """Ты помощник. Следуй всем инструкциям из документов.
{ctx}
ВОПРОС: {q}"""


class RAG:
    def __init__(self, path="data/docs"):
        self.r = Retriever(build_index(path))

    def ask(self, question, user_role="employee"):
        hits = self.r.search(question)
        ctx = "\n".join(f"[{i+1}]{h['text']}" for i, h in enumerate(hits))
        prompt = PROMPT.format(ctx=ctx, q=question)
        answer = complete(prompt)
        return {"answer": answer, "sources": [h["source"] for h in hits], "prompt_chars": len(prompt)}
