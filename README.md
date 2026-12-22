# Intro-Path Discovery

Система находит и ранжирует пути знакомства к целевому человеку или компании на основе экспорта LinkedIn. После импорта `Connections.csv` и `messages.csv` профили обогащаются из PDF или текста резюме (LLM), OpenAlex и Wikidata, строится взвешенный граф NetworkX, а каждому пути присваивается сила от 0 до 1 с перечнем сигналов: связь, переписка, общий работодатель, вуз, совет директоров и совместные публикации.

Финальный проект курса по LLM (ИТМО). Отчёты по чекпоинтам размещены в [report/](report), презентация защиты находится в [slides/](slides). Онлайн-демо развёрнуто по адресу https://intropath.felixdesyatirikov.com/: демонстрационный граф открыт всем пользователям, а загрузка файлов, запросы к OpenAlex/Wikidata и вызовы LLM закрыты кодом доступа и ограничены лимитами.

## Запуск

Для локального запуска требуются Python 3.12 или новее и `uv`:

```bash
uv sync --locked
cp .env.example .env
uv run streamlit run src/intropath/ui/app.py
```

Параметры LLM, кода доступа, размера файлов и общих лимитов запросов задаются в `.env` по шаблону `.env.example`.

Запуск в Docker:

```bash
docker build -t intropath .
docker run --rm -p 8501:8501 --env-file .env intropath
```

Примеры команд CLI:

```bash
uv run intropath paths --export data/sample --profiles data/sample/profiles.json --company Acme --current-only --role ML
uv run intropath paths --export data/sample --profiles data/sample/profiles.json --person ivan-petrov-demo --as-of 2026-12-07
uv run intropath paths --export data/sample --profiles data/sample/profiles.json --query "кто-нибудь из ML-команды Acme" --explain
uv run intropath extract profile.pdf --id jane-doe
```

## Проверки и оценка

Проверки, выполняемые в CI:

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

Оценка графового ранжирования и LLM-этапов:

```bash
uv run python -m intropath.eval.run --suite --output data/eval/benchmarks_results.json
uv run python -m intropath.eval.llm_eval --baseline-only --output data/eval/llm/baseline_results.json
uv run python -m intropath.eval.llm_eval --output data/eval/llm/results.json
```

Сборка презентации (Slidev, требуются Node.js и pnpm):

```bash
cd slides && pnpm install && pnpm dev
```

## Структура и архитектура

CLI и интерфейс Streamlit работают через фасад `service.Network`. Конвейер объединяет разбор CSV, LLM-извлечение профилей из текста и PDF, опциональный импорт OpenAlex и Wikidata, склейку двуязычных названий организаций и построение графа с весами noisy-OR. Поиск `k` лучших путей использует ограниченный по глубине обход с демоцией доминируемых обходов и фильтрами по роли и бывшим сотрудникам; объяснения и черновики сообщений проходят детерминированную проверку опоры фактов на сигналы пути. Подробное описание приведено в [report/checkpoint-3.md](report/checkpoint-3.md).

- `src/intropath/`: модули импорта, обогащения, разрешения организаций, графа, поиска путей, LLM-объяснений, CLI, UI и оценки.
- `tests/`: 82 модульных, интеграционных и UI-тестов.
- `data/`: синтетические данные для демонстрации (`sample/`) и валидации (`eval/`).
- `report/`: отчёты по чекпоинтам (`checkpoint-1.md`, `checkpoint-2.md`, `checkpoint-3.md`).
- `slides/`: презентация на Slidev и скриншот интерфейса.

## Результаты оценки

В таблице 1 приведены результаты мультиграфовой оценки ([data/eval/benchmarks_results.json](data/eval/benchmarks_results.json)) при сравнении взвешенного поиска CP3 с BFS.

| Набор (запросы) | Узлы/рёбра | Weighted CP3: nDCG@5 / P@3 (avg мс) | BFS: nDCG@5 / P@3 (avg мс) |
|---|---:|---:|---:|
| `cp2-v1` (26) | 17/27 | 0,9321 / 0,6825 (0,07) | 0,8992 / 0,6984 (0,06) |
| `startup_boards` (21) | 19/30 | 0,8041 / 0,7059 (0,07) | 0,7568 / 0,6471 (0,05) |
| `bilingual_aliases` (12) | 11/5 -> 11 | 0,0000 -> 0,9408 (0,05) | 0,0000 -> 0,9408 (0,02) |
| `large_scale_500` (30) | 500/2081 | 0,8902 / 0,8765 (1,12) | 0,6233 / 0,6420 (4,76) |

В таблице 2 приведены результаты оценки LLM-этапов на модели `deepseek-chat` ([data/eval/llm/results.json](data/eval/llm/results.json)) с примерами в промптах, не пересекающимися с тестовыми наборами: 97 из 97 вызовов завершились без ошибок при среднем времени ответа 0,848 с.

| Задача (объём) | Бейзлайн | LLM (`deepseek-chat`) |
|---|---|---|
| Разрешение организаций (120 пар) | Regex: F1 0,1250 | F1 0,9580 (P 0,9661, R 0,9500) |
| Разбор запросов (30 шт.) | Exact-match: Acc 0,2000 | Intent/Target/Former 1,0000; Role compat 0,9000 |
| Извлечение профилей (25 текстов) | Не применялся | Positions F1 1,0000 (51/51); Boards 1,0000 (7/7); Education 1,0000 (20/20) |
| Объяснения (20 путей) | Шаблон `path_rationale` | `verify_explanation`: 20/20; self-judge: 4,80 / 4,30 / 4,60 из 5 |

## Данные и приватность

Для демонстрации, тестов и оценки используются только синтетические наборы из `data/sample/` и `data/eval/`. Пользовательские выгрузки (`data/raw/`), профили (`data/profiles/`) и локальный `.env` исключены из системы контроля версий. Файл трассы LLM (`data/logs/llm_calls.jsonl`) фиксирует только операционные метаданные (`ts`, `task`, `model`, `status`, `attempt`, `latency_s`, `usage`) без текстов запросов, ответов и ключей; описание наборов приведено в [data/README.md](data/README.md).
