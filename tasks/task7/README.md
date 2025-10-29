# Задание 7. Аналитика покрытия и качества базы знаний

## Состав
- Золотой набор вопросов: `tasks/task7/golden_questions.jsonl`
- Скрипт оценки: `tasks/task7/evaluate.py`
- Логи оценок: `tasks/task7/logs.jsonl`, сводка: `tasks/task7/summary.json`
- Диаграмма последовательности: `tasks/task7/sequence.puml`

## Как запустить
```bash
python tasks/task7/evaluate.py \
  --index-dir tasks/task3/index \
  --model BAAI/bge-base-en-v1.5 \
  --golden tasks/task7/golden_questions.jsonl \
  --out-log tasks/task7/logs.jsonl \
  --out-summary tasks/task7/summary.json
```

Скрипт пройдёт по вопросам, выполнит запросы через RAG‑бот (`rag_repl.py`), сохранит результаты и посчитает метрики покрытия.

## Метрики
- coverage_ok: количество и доля успешных ответов
- coverage_missing: количество и доля корректных отказов («Я не знаю») для вопросов без покрытия
- avg_answer_len: средняя длина ответа
- sources_present: доля ответов с ненулевым списком источников

## Замечания
- Вопросы с ожидаемым отсутствием ответа помечены `expect_success: false`.
- Для них корректное поведение — «Я не знаю» или отказ из‑за фильтрации.
