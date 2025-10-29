# Задание 3. Создание векторного индекса базы знаний

## Модель эмбеддингов
- Используемая модель: `BAAI/bge-base-en-v1.5` (fastembed/FlagEmbedding совместимая)
- Размер эмбеддинга: 768
- Ссылка: https://huggingface.co/BAAI/bge-base-en-v1.5
- Причины выбора: качественный ретривал, локальная инференс-ONNX (через fastembed), без тяжёлых зависимостей.

## Процесс
1) Разбиение документов на чанки (~800 символов, пересечение 150).
2) Генерация эмбеддингов для каждого чанка.
3) Загрузка в FAISS (IndexFlatIP) + нормализация векторов для косинусного сходства.
4) Сериализация индекса и метаданных.

## Как собрать индекс
```bash
python tasks/task3/build_index.py \
  --kb-dir tasks/task2/knowledge_base \
  --out-dir tasks/task3/index \
  --model BAAI/bge-base-en-v1.5
```

## Как сделать запрос к индексу
```bash
python tasks/task3/query_index.py \
  --index-dir tasks/task3/index \
  --model BAAI/bge-base-en-v1.5 \
  --query "What is Synth Flux?"
```

В ответ выводятся top-k чанков с метаданными и score.

## Метрики
- База знаний: `tasks/task2/knowledge_base` (после замен из Задания 2)
- Документов: 33
- Чанков в индексе: 11402
- Время генерации эмбеддингов: ~1951 c
- Время сборки индекса: ~1951 c (включая скачивание ONNX и инференс)

## Пример запроса
Запрос: "What is Synth Flux?"

Top-3 результата (сокращённо):
- rank=1, score≈0.763, `The_Force.txt::chunk_3` — определение Synth Flux
- rank=2, score≈0.695, `The_Force.txt::chunk_4` — происхождение и свойства
- rank=3, score≈0.680, `The_Force.txt::chunk_8` — связанные разделы/контекст
