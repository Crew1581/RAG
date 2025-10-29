# Задание 6. Автоматическое ежедневное обновление базы знаний

## Состав
- Скрипт обновления индекса: `tasks/task6/update_index.py`
- Диаграмма архитектуры (PlantUML): `tasks/task6/architecture.puml`
- Пример cron‑задания: см. ниже

## Источник данных
По умолчанию — локальная папка с документами: `tasks/task2/knowledge_base/`.
Можно указать любую папку флагом `--source-dir`.

## Запуск обновления
Полный ребилд (рекомендуется для небольших объёмов):
```bash
python tasks/task6/update_index.py \
  --source-dir tasks/task2/knowledge_base \
  --index-dir tasks/task3/index \
  --model BAAI/bge-base-en-v1.5 \
  --mode full
```

Инкрементальный режим (добавляет новые/изменённые файлы; без удаления старых чанков в FAISS):
```bash
python tasks/task6/update_index.py \
  --source-dir tasks/task2/knowledge_base \
  --index-dir tasks/task3/index \
  --model BAAI/bge-base-en-v1.5 \
  --mode incremental
```

Логи сохраняются в `tasks/task6/update_logs.jsonl`.

## Формат лога (JSONL)
- timestamp
- mode (full|incremental)
- files_scanned / files_new / files_changed
- chunks_total
- embed_time_sec / total_time_sec
- errors (если были)

## Пример cron (каждый день в 06:00)
Открыть crontab:
```bash
crontab -e
```
Добавить строку (замените пути на свои):
```cron
0 6 * * * /usr/bin/python3 /home/crew/RAG/tasks/task6/update_index.py \
  --source-dir /home/crew/RAG/tasks/task2/knowledge_base \
  --index-dir /home/crew/RAG/tasks/task3/index \
  --model BAAI/bge-base-en-v1.5 \
  --mode full >> /home/crew/RAG/tasks/task6/cron.log 2>&1
```

## Диаграмма (PlantUML)
Файл: `tasks/task6/architecture.puml`
- Источник данных → Скрипт обновления → Чанки → Эмбеддинги → Индекс (FAISS)
- Логи процесса → JSONL
- Планировщик (cron) вызывает скрипт ежедневно

## Пример лога
Текстовый пример (как в задании):
```
index updated at 2025-10-28T19:38:57Z, 1 files added, 0 errors
```

Фактические JSONL-записи см. в `tasks/task6/update_logs.jsonl`. Пример последней записи (инкрементальный запуск):
```json
{"mode":"incremental","files_scanned":36,"files_new":1,"files_changed":33,"chunks_total":11404,"embed_time_sec":0.0,"total_time_sec":1.489,"dry_run":true,"timestamp":1761669538}
```
