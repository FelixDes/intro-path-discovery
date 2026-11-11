# Intro-Path Discovery

Система находит, через кого из ваших контактов LinkedIn можно познакомиться с нужным
человеком или компанией. Она импортирует контакты, обогащает профили, строит граф связей и
возвращает ранжированные пути знакомства. У каждого пути есть оценка силы от 0 до 1 и
перечень сигналов: связь в LinkedIn, переписка, общий работодатель, вуз, совет
директоров, совместные статьи.

Финальный проект курса по LLM (ИТМО). Отчёты по чекпоинтам лежат в [report/](report),
слайды защиты в [slides/](slides).

## Как пользоваться

1. Запустите интерфейс (см. ниже) и откройте http://localhost:8501.
2. Слева выберите "Демо-данные" или загрузите свой экспорт LinkedIn:
   Settings -> Data privacy -> Get a copy of your data. Нужен `Connections.csv`,
   по желанию `messages.csv` и JSON с обогащёнными профилями.
3. Выберите цель: компанию из списка (или введите название) либо человека.
4. Получите пути, отсортированные по силе. Если задана модель LLM, у каждого пути есть
   кнопка "Объяснить и написать запрос": она даёт короткое обоснование и черновик
   сообщения первому человеку в цепочке.

## Запуск (для разработчика)

Нужны [uv](https://docs.astral.sh/uv/) и Python 3.12+.

```bash
uv sync
cp .env.example .env          # укажите LLM endpoint и модель, без них LLM-функции отключены
uv run streamlit run src/intropath/ui/app.py
```

CLI:

```bash
uv run intropath paths --export data/sample --profiles data/sample/profiles.json --company Acme
uv run intropath paths --export data/sample --profiles data/sample/profiles.json --person ivan-petrov-demo --explain
uv run intropath extract profile.txt --id jane-doe   # текст профиля -> JSON Person (LLM)
```

Проверки (то же запускает CI):

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Слайды ([Slidev](https://sli.dev), нужны Node.js и pnpm):

```bash
cd slides && pnpm install && pnpm dev
```

## Компоненты

```
src/intropath/
  ingest/linkedin.py        разбор экспорта LinkedIn (Connections.csv, messages.csv)
  enrich/profile_extract.py LLM: текст профиля -> места работы с датами, образование
  resolve/orgs.py           нормализация названий организаций
  graph/scoring.py          веса сигналов, noisy-OR для силы ребра
  graph/build.py            граф: люди и рёбра с сигналами
  graph/paths.py            k лучших путей до человека или компании
  explain.py                LLM: объяснение пути и черновик просьбы о знакомстве
  llm/client.py             клиент OpenAI-совместимого API: JSON-ответ, повтор, журнал вызовов
  service.py                фасад для UI и CLI
  ui/app.py, cli.py         Streamlit и командная строка
  eval/metrics.py           Recall@k, MRR, nDCG@k
tests/                      модульные тесты и smoke-тест UI
data/sample/                синтетический экспорт для демо и тестов
report/                     отчёты по чекпоинтам (Markdown)
slides/                     презентация (Slidev)
```

Сила ребра считается как `1 - prod(1 - w_i)` по весам его сигналов, сила пути как
произведение сил рёбер. Поэтому лучшие пути находятся как k кратчайших путей с весом
ребра `-ln(strength)`. Подробнее в [report/checkpoint-1.md](report/checkpoint-1.md).

## LLM

Используется любой OpenAI-совместимый API: OpenRouter, YandexGPT, локальные Ollama или
vLLM. Endpoint, ключ и модель задаются в `.env` (`INTROPATH_LLM_*`). Каждый вызов
записывается в `data/logs/llm_calls.jsonl`.

## Данные и приватность

Репозиторий публичный. В git попадает только синтетический `data/sample/`; реальные
экспорты и профили кладите в `data/` (каталог в `.gitignore`), см. [data/README.md](data/README.md).
