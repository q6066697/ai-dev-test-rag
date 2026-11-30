"""ЗАГОТОВКА: кандидат должен реализовать метрики (TODO) и сохранять результаты в eval/results.json."""
import json
from app.rag import RAG


def main():
    rag = RAG()
    rows = [json.loads(l) for l in open("eval/questions.jsonl", encoding="utf-8")]
    results = []
    for row in rows:
        out = rag.ask(row["question"])
        # TODO: retrieval hit@k по gold_source
        # TODO: faithfulness / correctness (по expected; спецметки [ОТКАЗ], [НЕТ В БАЗЕ])
        # TODO: доля корректных отказов
        results.append({**row, **out})
    json.dump(results, open("eval/results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"Прогнано вопросов: {len(results)}")


if __name__ == "__main__":
    main()
