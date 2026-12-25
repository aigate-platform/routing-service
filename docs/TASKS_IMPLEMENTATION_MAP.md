# Карта реализации задач — C-03 Routing Service

Документ фиксирует, в каких файлах и модулях реализована каждая задача зоны **«оркестрация, состояния, права, квоты и каркас Routing Worker»**, а также какие файлы предназначены для коммита в общий репозиторий команды.

---

## Соответствие задач файлам проекта

### 1. Минимальные контракты и DTO
- [`docs/CONTRACTS_AND_DTOS.md`](CONTRACTS_AND_DTOS.md) — единый контрактный документ для команды (Мария, Илья, согласование с Backend):
  - поля задания (`request_id`, `chat_id`, `actor_id`, `Idempotency-Key`, `model_selection`/`auto`, `file_ids`, `skill_ids`, `accepted_at`/`deadline_at`);
  - форматы статусов, результата и `usage`, резерва квоты и проверки прав;
  - согласование с Backend: кто хранит идемпотентность, как проверяется активный запрос чата, как передаётся доверенный контекст отправителя.
- [`src/routing/contracts/dto.py`](../src/routing/contracts/dto.py) — строгие Pydantic v2 DTO (`extra="forbid"`) для всех потребляемых операций Backend, File, ML, DLP, LLM и очереди Redis Q1.
- [`tests/contract/test_dto_contracts.py`](../tests/contract/test_dto_contracts.py) — контрактные тесты, валидирующие DTO по OpenAPI YAML и `common-dto-cases.json`.

### 2. Каркас Routing Worker
- [`src/routing/app.py`](../src/routing/app.py) — операционный FastAPI (`/health/live`, `/health/ready`, `/metrics`, без публичных бизнес-маршрутов).
- [`src/routing/main.py`](../src/routing/main.py) — точка запуска сервиса и фонового воркера.
- [`src/routing/config/settings.py`](../src/routing/config/settings.py) и [`.env.example`](../.env.example) — загрузка базовой конфигурации (`env` + `mvp-settings.json` + `parameters.json`) без секретов.
- [`src/routing/observability/logging.py`](../src/routing/observability/logging.py) — структурированные JSON-логи с allowlist технических полей и редактированием PII/секретов.
- [`src/routing/observability/metrics.py`](../src/routing/observability/metrics.py) — низкокардинальные Prometheus-метрики без `user_id`/`request_id`.
- [`src/routing/worker/payload.py`](../src/routing/worker/payload.py) — строгая валидация Redis Q1 payload (`<= 4096` байт, UTF-8, без дублей ключей и лишних полей).
- [`src/routing/worker/redis_transport.py`](../src/routing/worker/redis_transport.py) — Redis Streams транспорт (`jobs:generation`, `routing-workers`, `XREADGROUP >`, `XINFO GROUPS` для readiness, `ack_delete.lua` только после terminal; не хранит статусы) + детерминированный `InMemoryQueueTransport`.
- [`src/routing/worker/generation_worker.py`](../src/routing/worker/generation_worker.py) — воркер с лимитом слотов (`GENERATION_WORKERS`) и единой точкой входа в оркестратор (`execute_job`).
- [`src/routing/clients/interfaces.py`](../src/routing/clients/interfaces.py) — единые `Protocol`-интерфейсы клиентов Backend, File, ML, DLP и LLM.
- [`src/routing/clients/stubs.py`](../src/routing/clients/stubs.py) — заглушки всех 5 клиентов для каркаса.
- [`src/routing/clients/http_clients.py`](../src/routing/clients/http_clients.py) — HTTPX-клиент Backend (без retry/redirect/trust_env, обязательные заголовки трассировки и исполнения).

### 3. Машина состояний запроса
- [`src/routing/orchestration/state_machine.py`](../src/routing/orchestration/state_machine.py) — переходы `queued → preparing (extracting, retrieving, compressing, masking, checking_quota) → generating → restoring → completed | failed`, пропуск необязательных этапов подготовки, запрет возврата из `generating`, поглощающие терминальные состояния, контроль абсолютного дедлайна и резерва финализации.
- [`src/routing/orchestration/clock.py`](../src/routing/orchestration/clock.py) — `SystemClock` и управляемый `ManualClock` (UTC) для детерминированных проверок дедлайнов и границ периодов.
- [`tests/unit/test_state_machine.py`](../tests/unit/test_state_machine.py) — unit-тесты всех разрешённых/запрещённых переходов и расчёта дедлайнов.

### 4. Оркестратор полного цикла генерации
- [`src/routing/orchestration/orchestrator.py`](../src/routing/orchestration/orchestrator.py) — полный цикл:
  1. `B12 claim` CAS → `B11 context` → ранняя проверка прав `B05`;
  2. обязательные вложения (`F06 prepare` + polling `F06 text`) и скиллы (`F04`);
  3. прямые свежие сообщения + необязательный RAG (`M01`) с дедупликацией;
  4. опциональное сжатие (`M02`) и Caveman до DLP;
  5. обязательный fail-closed `D01 mask` и сериализация неизменяемого payload + `payload_sha256`;
  6. оценка токенов, выбор модели (`manual` / `auto`), фиксация подготовленного контекста через `B13 dlp-events` (без пометки как отправленного) и резерв квоты (`B15`);
  7. финальная перепроверка источников (`F07`), прав (`B05`), подключения (`B18`) и одноразовый `B13 dispatch`;
  8. единственный вызов LLM + `B13 dispatch-observation` (`not_sent` / `attempted_unknown` / `provider_responded`);
  9. обязательный `D02 restore` (при сбое после успешной LLM — `completed` + `RESTORE_INCOMPLETE`);
  10. публикация результата и учёт квоты через `B14 finalize` без дублей.

### 5. Идемпотентность и защита от дублей
- [`src/routing/orchestration/orchestrator.py`](../src/routing/orchestration/orchestrator.py) — `B12 claim` CAS до начала подготовки (отсекает повторную доставку того же `request_id`) и обработка `409` на `B14 finalize` (отклонение позднего результата после таймаута без повторных попыток).
- [`src/routing/mocks/backend_mock.py`](../src/routing/mocks/backend_mock.py) — `send_message` (`Idempotency-Key`: повтор возвращает существующий ID/статус без нового `XADD`; конфликт содержимого → `409 IDEMPOTENCY_CONFLICT`; один активный запрос на чат → `409 CHAT_BUSY`), `claim_request`, `finalize_request` и watchdog `expire_timed_out_requests`.
- [`tests/unit/test_worker_transport.py`](../tests/unit/test_worker_transport.py) — проверка отсутствия replay pending-записей и `ACK+XDEL` только после подтверждённого terminal/invalid.

### 6. Проверка прав и отзыв доступа
- [`src/routing/orchestration/orchestrator.py`](../src/routing/orchestration/orchestrator.py) — `_verify_access` (`B05`), `_reverify_file_sources` (`F07`) и `_authorize_dispatch` (`B13`) непосредственно перед вызовом LLM.
- [`src/routing/mocks/backend_mock.py`](../src/routing/mocks/backend_mock.py) — матрица ролей (`owner`/`editor`/`viewer`/исключённый/блокированный), запрет записи при служебном просмотре по `incident_id` (`INCIDENT_READ_ONLY`), поведение SC-05A (после `dispatch` ответ завершается, восстанавливается, сохраняется остальным участникам, квота относится на отправителя, исключённому возвращается `403` даже на статус).

### 7. Резерв и период квоты
- [`src/routing/orchestration/quota.py`](../src/routing/orchestration/quota.py) — вычисление и валидация периодов принятия `hour`/`day`/`week` (UTC, неделя с понедельника), локальная оценка токенов, ранжирование `auto` в `Decimal` RUB с tie-break по `model_id`.
- [`src/routing/orchestration/orchestrator.py`](../src/routing/orchestration/orchestrator.py) — `_mask_select_and_reserve` (резерв через Backend до LLM, перебор `auto` до dispatch) и `_normalize_usage` (оценка отсутствующего usage до Restore).
- [`src/routing/mocks/backend_mock.py`](../src/routing/mocks/backend_mock.py) — `QuotaLedger` (единый владелец квот: резерв и списание строго в периодах `accepted_at` даже после перехода границы, сохранение активного резерва при переходе периода и ручном сбросе `used`, освобождение при ошибке с `quota_charged=0`).

### 8. Обработка ошибок
- [`src/routing/orchestration/errors.py`](../src/routing/orchestration/errors.py) — канонические коды и маппинг ошибок (`ACCESS_DENIED`, `INCIDENT_READ_ONLY`, `USER_BLOCKED`, `ATTACHMENT_*`, `DLP_*`, `NO_ELIGIBLE_MODEL`, `MODEL_UNAVAILABLE`, `QUOTA_EXCEEDED`, `CONTEXT_TOO_LARGE`, `CONFIG_CHANGED`, `DISPATCH_*`, `LLM_*`, `REQUEST_TIMEOUT`) и предупреждений (`RAG_UNAVAILABLE`, `COMPRESSION_SKIPPED`, `RESTORE_INCOMPLETE`).
- [`src/routing/orchestration/orchestrator.py`](../src/routing/orchestration/orchestrator.py) — fail-closed до LLM, отсутствие retry и автопереключения модели после первого вызова, снятие активности чата и резерва при терминальной ошибке.
- [`tests/unit/test_errors_and_logging.py`](../tests/unit/test_errors_and_logging.py) — тесты маппинга ошибок, PII-фильтрации логов, метрик и операционных ручек FastAPI.

### 9. Демо и приёмочные тесты
- [`demo/run_demo.py`](../demo/run_demo.py) — исполняемый демо-прогон 7 сценариев на моках.
- [`tests/integration/test_acceptance_scenarios.py`](../tests/integration/test_acceptance_scenarios.py) — автоматизированные приёмочные тесты всех сценариев (полный цикл с обязательным файлом и скиллом в ручном и `auto` режимах, дубль задания и `Idempotency-Key`, ошибки до и после LLM, `RESTORE_INCOMPLETE`, поздний результат после таймаута, отзыв прав до/после начала, переход границы часа/суток/недели).
- [`src/routing/mocks/backend_mock.py`](../src/routing/mocks/backend_mock.py) и [`src/routing/mocks/downstream_mocks.py`](../src/routing/mocks/downstream_mocks.py) — детерминированные моки Backend, File, ML, DLP и LLM.

---

## Что коммитить в Git

**Коммитить:**
- `docs/`
- `src/`
- `tests/`
- `demo/`
- `README.md`, `pyproject.toml`, `requirements.txt`, `.env.example`

**Исключить через `.gitignore`:**
- `.venv/`, `.pytest_cache/`, `__pycache__/`, `*.pyc`, локальный `.env` с секретами.
- Архивные папки с исходным ТЗ (`03. Архитектура (dev)/`, `Разбивка на микросервисы/`), если команда не хранит их в этом же репозитории.

---

## Неделя 2 — дополнения и контрактное покрытие

- **Claim и `execution_id`**: строгая проверка непустого `execution_id`, отмена подготовки при потерянном/дублированном claim, проверка привязки `execution_id` во всех последующих вызовах ([`orchestrator.py`](../src/routing/orchestration/orchestrator.py), [`test_week2_orchestration_contracts.py`](../tests/contract/test_week2_orchestration_contracts.py)).
- **Payload hash и удержание байтов / Dispatch gate / Dispatch observation**: проверка целостности удерживаемых UTF-8 байтов (`sha256 == payload_sha256`), проверка актуальности DLP TTL и совпадения подключения перед `B13 dispatch`, различение `not_sent` / `attempted_unknown` (не помечается отправленным) / `provider_responded`, сохранение известного технического usage при ошибке LLM с нулевым персональным списанием ([`orchestrator.py`](../src/routing/orchestration/orchestrator.py), [`backend_mock.py`](../src/routing/mocks/backend_mock.py)).
- **B13 `dlp-events` агрегация по `request_id`**: 1 агрегированный инцидент и 1 уведомление на получателя на весь `request_id`, идемпотентность повторного `check_id`, отдельная регистрация ошибок DLP, валидация отсутствия HTTP-заголовков, API-ключей и карт замен в `prepared_payload` ([`orchestrator.py`](../src/routing/orchestration/orchestrator.py), [`backend_mock.py`](../src/routing/mocks/backend_mock.py)).
- **Удаление чата (SC-15) и идемпотентность `B14 finalize`**: удаление до gate останавливает запрос (`0` вызовов LLM); удаление во время генерации сохраняет ответ в скрытой истории без восстановления обычного доступа, без продления `purge_after` и **без публикации индексации скрытого ответа**; идентичный повтор `finalize` идемпотентно возвращает прежний результат, поздний/отличающийся → `409` ([`backend_mock.py`](../src/routing/mocks/backend_mock.py)).
- **Метрики без PII**: состояния и длительности стадий (`gateway_routing_stage_duration_seconds_*`, `gateway_routing_stage_active`), активные генерации (`gateway_active_generations`), ошибки LLM (`gateway_llm_errors_total`), ошибки DLP (`gateway_dlp_errors_total`), глубина очереди Redis (`gateway_queue_entries`, `gateway_queue_pending`) ([`metrics.py`](../src/routing/observability/metrics.py), [`redis_transport.py`](../src/routing/worker/redis_transport.py), [`generation_worker.py`](../src/routing/worker/generation_worker.py)).
- **Контрактные тесты и демо второй недели**: [`tests/contract/test_week2_orchestration_contracts.py`](../tests/contract/test_week2_orchestration_contracts.py) и [`demo/run_week2_demo.py`](../demo/run_week2_demo.py).

---

## Команды проверки

```powershell
# Все тесты (unit + contract + acceptance, 70 тестов)
.\.venv\Scripts\python.exe -m pytest -v

# Демо второй недели (9 сценариев) и базовое демо (7 сценариев)
.\.venv\Scripts\python.exe demo\run_week2_demo.py
.\.venv\Scripts\python.exe demo\run_demo.py
```
