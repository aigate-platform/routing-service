# C-03 Routing Service — Оркестрация, состояния, права и квоты

Реализация зоны ответственности команды Роутинга:
- **Минимальные контракты и DTO**: [`docs/CONTRACTS_AND_DTOS.md`](docs/CONTRACTS_AND_DTOS.md), [`src/routing/contracts/dto.py`](src/routing/contracts/dto.py)
- **Каркас Routing Worker**: операционный FastAPI (`/health/live`, `/health/ready`, `/metrics` без публичных бизнес-ручек), Redis Streams транспорт (`jobs:generation`, `routing-workers`, `ack_delete.lua`), PII-безопасные JSON-логи, интерфейсы и заглушки для Backend, File, ML, DLP и LLM.
- **Машина состояний запроса**: `queued → preparing (extracting, retrieving, compressing, masking, checking_quota) → generating → restoring → completed | failed`, терминальные состояния без автоповторов и восстановления потерянных задач.
- **Оркестратор полного цикла**: контекст, обязательные вложения, скиллы, необязательный RAG, сжатие, fail-closed DLP Mask, выбор модели (manual/auto), резерв квоты по периодам принятия (`accepted_at`), повторная проверка прав/источников, одноразовый Dispatch, вызов LLM, обязательный Restore (`RESTORE_INCOMPLETE`), финализация через Backend.
- **Контекст, клиенты File/ML/DLP, Mask/Restore** (зона Марии): [`docs/CONTEXT_FILE_ML_DLP.md`](docs/CONTEXT_FILE_ML_DLP.md), [`src/routing/context/`](src/routing/context/), [`src/routing/clients/downstream_http.py`](src/routing/clients/downstream_http.py).
- **Референсные моки, демо и приёмочные тесты**: [`src/routing/mocks/`](src/routing/mocks/), [`demo/run_demo.py`](demo/run_demo.py), [`tests/`](tests/).

## Быстрый старт

```powershell
# 1. Создать виртуальное окружение и установить зависимости
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Запустить все unit-, contract- и приёмочные тесты
.\.venv\Scripts\python.exe -m pytest -v

# 3. Запустить сквозное демо на моках (7 сценариев)
.\.venv\Scripts\python.exe demo\run_demo.py

# 4. Запустить операционный сервис Routing Worker (требует заполненный .env / REDIS_URL)
.\.venv\Scripts\python.exe -m routing.main
```

## Структура проекта

```text
docs/CONTRACTS_AND_DTOS.md          — единый контрактный документ для Марии, Ильи и Backend
src/routing/
  contracts/dto.py                  — строгие Pydantic v2 DTO (extra="forbid")
  config/settings.py                — загрузка env + mvp-settings.json + parameters.json
  observability/
    logging.py                      — JSON-логи с allowlist полей и маскированием PII/токенов
    metrics.py                      — Prometheus-метрики низкой кардинальности
  clients/
    interfaces.py                   — единые Protocol-интерфейсы (Backend, File, ML, DLP, LLM)
    stubs.py                        — заглушки для каркаса
    http_clients.py                 — HTTPX-клиент Backend без retry/redirect
    downstream_http.py              — HTTPX-клиенты File, ML, DLP без retry/redirect
    factory.py                      — выбор реализаций File, ML, DLP по конфигурации
  interop/client.py                 — клиент чужого DLP (Interop v1.0, демонстрационный режим)
  context/
    assembler.py                    — сборка контекста: роли, порядок, авторство, дедупликация
    budget.py                       — бюджет окна (интерфейс оценки токенов для Ильи)
    compression.py                  — вход и результат сжатия M02 (все текстовые роли)
    rag.py                          — права, дубликаты и количество фрагментов RAG
    fragments.py                    — ContextFragment / FragmentKind
  worker/
    payload.py                      — строгая валидация Redis Q1 payload (<=4096B, без дублей ключей)
    redis_transport.py              — Redis Streams (XREADGROUP >, XINFO GROUPS, ack_delete.lua) + InMemory
    generation_worker.py            — воркер с лимитом слотов и единой точкой входа в оркестратор
  orchestration/
    clock.py                        — SystemClock / ManualClock (UTC)
    state_machine.py                — машина состояний запроса и контроль дедлайна
    errors.py                       — канонический маппинг ошибок и предупреждений
    quota.py                        — периоды принятия (hour/day/week UTC) и ранжирование auto (Decimal RUB)
    orchestrator.py                 — оркестратор полного цикла генерации
  mocks/
    backend_mock.py                 — референсный мок Backend (идемпотентность, права, квоты, watchdog)
    downstream_mocks.py             — референсные моки File, ML, DLP, LLM
  app.py                            — операционный FastAPI (/health/live, /health/ready, /metrics)
  main.py                           — точка запуска сервиса и воркера
demo/run_demo.py                    — демонстрационный прогон всех 7 сценариев на моках
demo/run_demo_week2.py              — демо второй недели: контекст, сжатие, Mask/Restore, Interop
scripts/smoke_integration.py        — проверка настоящих File, ML, DLP (docs/INTEGRATION_WEEK3.md)
tests/
  contract/test_dto_contracts.py    — проверка DTO по официальным OpenAPI YAML и common-dto-cases.json
  unit/test_state_machine.py        — тесты переходов машины состояний и дедлайнов
  unit/test_errors_and_logging.py   — тесты маппинга ошибок, PII-фильтрации логов и метрик
  unit/test_worker_transport.py     — тесты Redis-валидации, ACK+XDEL, отсутствия replay и слотов
  integration/test_acceptance_scenarios.py — сквозные приёмочные тесты всех сценариев
```
