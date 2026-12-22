# Минимальные контракты и DTO — Routing Service (C-03)

Единый справочник минимальных структур данных и правил взаимодействия для команды Роутинга (оркестрация, клиенты, моки Марии и Ильи) и согласования с командой Backend (C-02).

Нормативные источники истины:
- `appendices/openapi/backend.yaml`, `file.yaml`, `ml.yaml`, `dlp.yaml`, `public-api.yaml`
- `05_Межсервисные_API_контракты.md`, `07_Redis_и_структура_очередей.md`, `appendices/mvp-settings.json`

Все Pydantic v2 DTO реализованы строго с `extra="forbid"` (`additionalProperties: false`) в [`src/routing/contracts/dto.py`](../src/routing/contracts/dto.py).

---

## 1. Согласование границ с Backend (C-02)

| Вопрос | Согласованное правило | Владелец |
|---|---|---|
| **Кто хранит идемпотентность** | Backend в PostgreSQL. Заголовок `Idempotency-Key` на `POST /api/v1/chats/{id}/messages` (B09) привязан к `(actor_id, chat_id, Idempotency-Key, canonical payload hash)`. Повтор идентичной технической отправки возвращает прежний `request_id` и актуальный статус **без нового `XADD`** в Redis. Повтор того же `Idempotency-Key` с другим содержимым отклоняется с `409 Conflict` (`IDEMPOTENCY_CONFLICT`). На стороне Routing повторная доставка в Redis защищена одноразовым `B12 POST /internal/v1/requests/{id}/claim` CAS (`queued → processing`) до начала подготовки. | Backend (HTTP B09 + PG CAS), Routing (B12 claim до подготовки) |
| **Как проверяется активный запрос чата** | Backend атомарно в PostgreSQL (уникальное ограничение на нетерминальный запрос в `chat_id`) разрешает ровно **один** активный запрос на чат независимо от числа редакторов; разные чаты исполняются параллельно. Попытка второго запроса в занятый чат — `409 Conflict` (`CHAT_BUSY`). Активность чата снимается атомарно в `B14 finalize` (или watchdog-таймауте Backend). | Backend |
| **Как передаётся доверенный контекст отправителя** | В Redis Stream `jobs:generation` передаются **только** `request_id` и `deadline_at` (без текста, `actor_id`, файлов, скиллов и PII). После однократного `B12 claim` Routing получает одноразовый `execution_id` и запрашивает доверенный снимок через `B11 GET /internal/v1/requests/{id}/context` с заголовками `Authorization: Bearer <service-token>`, `X-Trace-Id`, `X-Request-Id`, `X-Execution-Id`. Backend сам выводит `actor_id`, `scope` и `accepted_at` из захваченного `request_id + execution_id`; клиент/Routing не могут подменить `actor_id`. | Backend (источник истины), Routing (передаёт только `X-Request-Id` + `X-Execution-Id`) |

---

## 2. Поля задания генерации

### 2.1. Приём сообщения (Public B09, Backend)
- **Endpoint:** `POST /api/v1/chats/{id}/messages`
- **Обязательные заголовки:** `Idempotency-Key` (идентификатор технической отправки, 1..128 симв.), `X-CSRF-Token`, session cookie.
- **Тело `MessageSend`:**
  - `text: str` (minLength 1) — текст сообщения
  - `model: str` — ID конкретной модели или `"auto"`
  - `file_ids: list[str]` — уникальные ID вложений в порядке выбора
  - `skill_ids: list[str]` — уникальные ID скиллов в порядке выбора
- **Ответ `202 Accepted` (`Accepted`):**
  - `request_id`, `message_id`, `chat_id`, `status`, `accepted_at` (UTC RFC3339).

### 2.2. Транспортная запись очереди Q1 (Redis Stream `jobs:generation`)
- Consumer group: `routing-workers`.
- Ровно одно поле `payload` (UTF-8 JSON, `<= 4096` байт, без лишних полей и дублей ключей):
```json
{"request_id": "req-001", "deadline_at": "2026-12-06T12:10:00Z"}
```
- Redis — **только транспорт**, не источник истины о статусах. Запрещены `XCLAIM`, `XAUTOCLAIM`, `NOACK`, чтение `0`/PEL при старте, автоповтор и восстановление потерянных задач.
- `XACK + XDEL` выполняется атомарно через `ack_delete.lua` **только после подтверждённого терминального статуса в Backend** (либо при невалидном транспортном payload).

### 2.3. Полный доверенный контекст задания (`B11 RequestContext` + поля задания)

Соответствие обязательных полей задания из ТЗ команды контрактам Backend:

| Логическое поле задания | Поле DTO / Заголовок | Где фиксируется |
|---|---|---|
| Идентификатор запроса | `request_id` | B09, Redis `GenerationJob`, B11, B12, B13, B14, B15 |
| Чат | `chat_id`, `scope.chat_id` (`scope.project_id`) | B09, B11 `RequestContext` |
| Отправитель | `actor_id` (доверенный, выводится Backend) | B11 `RequestContext` (не в Redis!) |
| Техническая отправка | `Idempotency-Key` (заголовок B09) | Backend PG (`backend.requests`) |
| Модель или `auto` | `model_selection` (`"<model_id>"` или `"auto"`) + список `models: list[Model]` | B11 `RequestContext` |
| Файлы | `file_ids: list[str]` | B09, F01 bind, B11 `RequestContext` |
| Скиллы | `skill_ids: list[str]` | B09, B11 `RequestContext` |
| Время принятия | `accepted_at` (UTC RFC3339) и `deadline_at` (`accepted_at + 600s`) | B09, B11 `RequestContext` |

---

## 3. Статусы и машина состояний

### 3.1. Полный набор статусов (`RequestStatus`)
- Начальный: `queued`
- Подготовка (`Preparing`):
  - `preparing`
  - `extracting` (извлечение обязательных вложений F06)
  - `retrieving` (необязательный RAG M01)
  - `compressing` (опциональное сжатие M02 + Caveman)
  - `masking` (обязательное маскирование DLP D01)
  - `checking_quota` (оценка токенов, выбор модели, резерв квоты B15, проверка прав B05/F07)
- Выполнение:
  - `generating` (единственный вызов LLM после B13 dispatch)
  - `restoring` (обязательный вызов DLP Restore D02)
- Терминальные (поглощающие, без переходов наружу):
  - `completed`
  - `failed`

### 3.2. Контракт B12 (Claim & Stage)
- `POST /internal/v1/requests/{id}/claim` (`X-Trace-Id`):
  - Request: `{"worker_id": "routing-worker-..."}`
  - Response `200`: `{"request_id": "...", "execution_id": "...", "deadline_at": "..."}`
  - `409 Conflict`: уже захвачен другим воркером или терминальный → **не исполнять**.
- `PATCH /internal/v1/requests/{id}/stage` (`X-Trace-Id`, `X-Request-Id`, `X-Execution-Id`):
  - Request: `{"stage": "<Preparing..Restoring>", "warnings": [...]}`
  - Response `200`: `{"accepted": true}`

---

## 4. Результат, доставка и Usage (`B14 Finalize`)

- **Endpoint:** `POST /internal/v1/requests/{id}/finalize` (`X-Trace-Id`, `X-Request-Id`, `X-Execution-Id`)
- **Различение состояний доставки (`DeliveryStatus`):**
  - `not_sent` — ошибка до вызова LLM или достоверный отказ соединения до отправки; подготовленный контекст **не** помечается как отправленный.
  - `attempted_unknown` — сетевая неопределённость / таймаут после `B13 dispatch`; повтор запрещён.
  - `provider_responded` — получен ответ провайдера.
- **Usage (`Usage`):**
  - `input_tokens: int | None`
  - `output_tokens: int | None`
  - `kind: "actual" | "estimated" | "unknown"`
  - При `status="completed"`: обязательны `dispatch_id`, `model_id`, `delivery="provider_responded"`, `answer`, и числовые `input_tokens`, `output_tokens` с `kind` ∈ `{"actual", "estimated"}`. Если провайдер не вернул usage (или часть его), отсутствующие поля оцениваются локально **до Restore**, `kind="estimated"`.
  - При `status="failed"`: обязателен `error: ErrorDTO`; персональное списание `quota_charged = 0`, известный `usage` сохраняется только технически.
- **Response `200` (`FinalizeResponse`):**
  - `request_id`, `status` (`completed` | `failed`), `quota_charged` (`int >= 0`), `message_id` (опц., при `completed`).
- **Поздний результат:** после терминального таймаута `B14 finalize` возвращает `409 Conflict` без изменения статуса, истории и квоты.

---

## 5. Квоты и периоды принятия (`B15`)

Backend — **единственный владелец персональных квот**. Routing не списывает токены и не мутирует квоты.

- **Check:** `POST /internal/v1/quotas/check` (`X-Trace-Id`, `X-Request-Id`, `X-Execution-Id`)
- **Reserve:** `POST /internal/v1/quotas/reserve` (`X-Trace-Id`, `X-Request-Id`, `X-Execution-Id`)
- **Request (`QuotaCheck`):**
```json
{
  "request_id": "req-001",
  "model_id": "model-01",
  "estimate": {"input_tokens": 1200, "output_tokens": 512}
}
```
- **Response `200` (`QuotaResult`):**
  - `eligible: bool`
  - `periods: list[QuotaPeriod]` — три периода принятия (`hour`, `day`, `week`), каждый содержит `period`, `period_id`, `starts_at`, `ends_at`, `limit`, `used`, `reserved`, `remaining` (`>= 0`).
  - `reservation_id: str` — обязателен при `eligible=true` на `/reserve`.
  - `reason_code: str` — обязателен при `eligible=false` на `/reserve`.
- **Правило периодов (SC-10A):**
  - Все три периода (`hour`, `day`, `week`, UTC, неделя с понедельника 00:00Z) определяются строго по `accepted_at` запроса.
  - Резерв и финальное списание относятся к периодам `accepted_at` даже после перехода границы часа/суток/недели.
  - Активный резерв не теряется при переходе границы периода и не стирается ручным сбросом `used`.
  - Routing передаёт `X-Request-Id`/`X-Execution-Id` и `request_id` (по которому Backend берёт `accepted_at`), а также валидирует согласованность возвращённых `QuotaPeriod` с вычисленными периодами `accepted_at` (см. `compute_acceptance_periods` в `src/routing/orchestration/quota.py`).

---

## 6. Проверка прав, DLP и одноразовый Dispatch (`B05`, `F07`, `D01`, `D02`, `B13`)

1. **`B05 POST /internal/v1/access/check`** — проверка прав `action` (`write`, `dispatch`, `read`, `investigate`, ...) по `scope`, `request_id + execution_id` (или `actor_id` для прямых проверок) и `sources`. Служебный просмотр по `incident_id` **никогда** не даёт права `write`/`dispatch`.
2. **`D01 POST /internal/v1/dlp/mask`** — синхронное маскирование упорядоченных `Fragment(id, text)`. Fail-closed: проверяются `request_id`, `check_id`, порядок/ID фрагментов и `expires_at >= deadline_at`.
3. **`B13 POST /internal/v1/requests/{id}/dlp-events`** — фиксация результата DLP (`done` + `prepared_payload` + `payload_sha256` точных UTF-8 байтов, или `failed` + `error_code`). **Не означает отправку в LLM.**
4. **`F07 POST /internal/v1/sources/files/read`** — финальная перепроверка версий и доступности включённых файлов непосредственно перед dispatch.
5. **`B13 POST /internal/v1/requests/{id}/dispatch`** — атомарная точка невозврата:
   - Request: `model_id`, `reservation_id`, `check_id`, `payload_sha256`, `sources`, `settings_version`, `model_config_version`.
   - Response `200`: `dispatch_id`, `authorized_at`.
   - При отказе (`403`/`404`/`409`, включая `CONFIG_CHANGED`) или потере ответа — **0 вызовов LLM**, контекст не помечается отправленным.
   - После подтверждённого `dispatch_id`: отзыв прав или удаление чата не отменяют генерацию; результат сохраняется, расход относится к отправителю, исключённому не отдаётся даже статус (SC-05A).
6. **`B13 POST /internal/v1/requests/{id}/dispatch-observation`** — фиксация `not_sent` / `attempted_unknown` / `provider_responded`.
7. **`D02 POST /internal/v1/dlp/restore`** — обязательный вызов после успешного LLM. При `incomplete=true` или ошибке D02 после успешного LLM — завершение `completed` с исходным ответом модели, предупреждением `RESTORE_INCOMPLETE` и штатным `usage`.

---

## 7. Интерфейсы для Марии и Ильи

Единые Python-протоколы клиентов находятся в [`src/routing/clients/interfaces.py`](../src/routing/clients/interfaces.py):
- `BackendClientProtocol`
- `FileClientProtocol`
- `MLClientProtocol`
- `DLPClientProtocol`
- `LLMClientProtocol`

Все методы принимают и возвращают строго типизированные DTO из [`src/routing/contracts/dto.py`](../src/routing/contracts/dto.py). Референсные моки для локальной разработки и тестов находятся в [`src/routing/mocks/`](../src/routing/mocks/).
