# Задание 2. Подготовка базы знаний

Цель: создать уникальную локальную базу знаний на основе изменённого фандома, невидимую для LLM.

## Структура

```
tasks/task2/
  knowledge_base/           # итоговые очищенные документы (30+)
  sources/
    starwars_pages.txt      # список исходных страниц (минимум 30)
  scripts/
    prepare_kb.py           # загрузка → очистка → замены → сохранение
  terms_map.json            # словарь замен (исходное → вымышленное)
```

## Инструкция

1) Заполните `sources/starwars_pages.txt` (30+ ссылок на страницы фандома).
2) Проверьте/дополните `terms_map.json` — словарь замен.
3) Запустите подготовку:

```bash
python tasks/task2/scripts/prepare_kb.py \
  --sources tasks/task2/sources/starwars_pages.txt \
  --out-dir tasks/task2/knowledge_base \
  --terms tasks/task2/terms_map.json
```

Результат: в `knowledge_base/` появятся 30+ документов с заменёнными терминами.

## Примечания

- Тексты очищаются от HTML, нормализуются пробелы, сохраняются постранично.
- Замены производятся по словарю с учётом разных регистров.
- Старайтесь включать имена, расы, планеты, технологии, события.

## Взятая вселенная и примеры замен

- Базовая вселенная: Star Wars (fandom.wiki).
- Примеры замен (фрагмент):
  - "Darth Vader" → "Xarn Velgor"
  - "Death Star" → "Void Core"
  - "The Force" → "Synth Flux"
  - "Jedi" → "Aethri"
  - "Sith" → "Noctar"
  - "Coruscant" → "Korvasson"
  - "Tatooine" → "Dunara"
  - "Hyperdrive" → "Phase-Slip Engine"

Все соответствия см. в `terms_map.json`. После преобразования тексты логичны и читабельны, но не совпадают с исходным лором, что предотвращает ответы «по памяти» модели и заставляет RAG использовать индекс.


