# Контекст, клиенты File/ML, Mask/Restore — зона Марии (C-03)

Задачи из распределения Данила от 15.12: сценарии «Сбор контекста, RAG, сжатие», «Загрузка и обработка
вложения», «Нативное маскирование и восстановление», клиенты File и ML.

Строится поверх каркаса Александры ([CONTRACTS_AND_DTOS.md](CONTRACTS_AND_DTOS.md)): те же DTO
(`routing.contracts.dto`) и протоколы клиентов (`routing.clients.interfaces`).

## Что где лежит

| Задача | Файлы |
|---|---|
| Клиенты File (F04, F06, F07), ML (M01, M02), DLP (D01, D02) по OpenAPI | `src/routing/clients/downstream_http.py` (`HttpFileClient`, `HttpMLClient`, `HttpDLPClient`); подключены в `main.py`: при заданном `FILE_BASE_URL` / `ML_BASE_URL` / `DLP_BASE_URL` работает HTTP-клиент, иначе заглушка |
| Моки Backend, File, ML, DLP | `src/routing/mocks/` (каркас Александры, используются как есть) |
| Сбор контекста | `src/routing/context/assembler.py` → `assemble_context()`; оркестратор вызывает его в `_build_context_items` |
| Фрагмент контекста (общая структура) | `src/routing/context/fragments.py` → `ContextFragment`, `FragmentKind` |
| Бюджет окна (стык с Ильёй) | `src/routing/context/budget.py` → `TokenEstimatorProtocol`, `fit_to_budget()`, `budget_model()` |
| Точки расширения сжатия | `src/routing/context/compression.py` → `select_compressible()`, `merge_compressed()` |
| Обязательное вложение, Mask, Restore | оркестратор Александры (`_prepare_and_fetch_files`, `_run_dlp_mask`, `_restore_answer`), проверено тестами ниже |
| Тесты | `tests/unit/test_context_assembly.py`, `tests/contract/test_downstream_http_clients.py`, `tests/integration/test_context_mask_restore.py` |

## Правила сборки контекста

Порядок фрагментов всегда один и тот же:

| # | Фрагмент | Роль | Обязательный | Можно сокращать/сжимать |
|---|---|---|---|---|
| 1 | Системный промпт + инструкция Caveman | `system` | да | нет |
| 2 | Скиллы в порядке выбора (повтор ID пропускается) | `user` | да | нет |
| 3 | Недавняя история напрямую, с авторством `[Имя]` у реплик пользователей | `user` / `assistant` | нет | да |
| 4 | Текст обязательных вложений, целиком | `user` | да | нет |
| 5 | Фрагменты RAG (дополнение к истории) | `user` | нет | да |
| 6 | Текущий вопрос | `user` | да | нет |

- Скиллы получают роль `user`, а не `system`: системный промпт главнее, а скилл не даёт системного
  приоритета (FR-CTX-004, SC-03 п.5). В каркасе Александры скиллы были `system`, это изменено.
- Дедупликация: текущий вопрос и повторные сообщения не попадают в историю; файл, приложенный дважды,
  включается один раз; RAG не повторяет источники, уже включённые как история или вложение, и тексты,
  совпадающие с уже включёнными (без учёта регистра и пробелов).
- Только текст: сегмент вложения с NUL-байтом (бинарный оригинал вместо извлечённого текста) даёт
  `ATTACHMENT_FAILED`, LLM не вызывается.
- Бюджет окна применяется ДО DLP Mask: сначала убирается RAG (с конца, наименее релевантный), затем
  старая история. Обязательное не удаляется никогда; если не помещается, возвращается `CONTEXT_TOO_LARGE` с
  `details.reason = "mandatory_context_exceeds_window"`, `mandatory_tokens`, `limit`. Поскольку
  сокращение идёт до Mask, DLP проверяет уже итоговый текст. Повторная проверка после Mask и повторное
  маскирование остаются в оркестраторе (`_mask_select_and_reserve`).
- Сжатие (M02): в ML уходят только необязательные фрагменты (история, RAG). Реального LLMLingua-2 на
  первой неделе нет: ML-мок возвращает текст почти как есть, Caveman — одна строка в системном промпте.

## Интерфейс для Ильи (оценка токенов)

```python
class TokenEstimatorProtocol(Protocol):
    def estimate_input_tokens(self, fragments: Sequence[ContextFragment], model: ModelDTO) -> int: ...

fit_to_budget(fragments, model, estimator=<твоя реализация>)  # -> BudgetResult(fragments, estimated_input_tokens, limit, dropped_ids, changed)
```

`ContextFragment` содержит `fragment_id`, `role`, `text`, `mandatory`, `source`, `kind`. По умолчанию
работает `LocalTokenEstimator` (та же формула, что `estimate_messages_tokens` в `quota.py`).
`changed=True` означает, что текст изменился и нужен новый DLP Mask с новым `check_id`.

## Список неизвестных полей

Здесь собраны поля DTO, смысл или источник которых контракты не фиксируют однозначно. В скобках указано,
какое допущение сделано сейчас. Это вопросы к соседним командам и архитектору.

### Backend — `RequestContextDTO` (B11)
- `history`: входит ли в неё текущий вопрос? (Допущение: может входить, поэтому он исключается по `id`.)
  Сколько сообщений отдаёт Backend и кто ограничивает их число до `rag.recent_messages = 6`? (Сейчас
  Routing берёт последние 6.)
- `question.author_label`, `history[].author_label`: что это — ФИО, логин или отображаемое имя? Есть ли
  оно в личном чате? (Допущение: подпись для совместных чатов, проходит через DLP вместе с текстом.)
- `system_prompt`: может ли быть пустым? (Допущение: да, тогда системного фрагмента нет.)
- `caveman_mode`: тексты инструкций для `lite`/`medium`/`strong` в контрактах не заданы. (Сейчас это
  заглушки `CAVEMAN_INSTRUCTIONS` в оркестраторе.)
- `compression.parameters`: в MVP обязательно пустой; какие параметры появятся потом, неизвестно.

### File Service — `SkillDTO`, `FileInfoDTO`, `SourceTextDTO` (F04, F06, F07)
- `SkillDTO.name`, `SkillDTO.description`: нужно ли передавать их в LLM? (Сейчас передаётся только
  `text` с меткой `[Skill <id>]`.)
- `SourceSegmentDTO.locator` (page/sheet/section/start_char/end_char): нужно ли показывать модели номера
  страниц и листов? (Сейчас сегменты склеиваются переводом строки, `locator` не используется.)
- `FileInfoDTO.error_code`: список значений не определён. (Сейчас любой `failed` / 409 → `ATTACHMENT_FAILED`.)
- `FileInfoDTO.version`: может быть `null`, пока текст не готов. Совпадает ли `version` у готового
  `SourceText` с тем, что проверяет F07? (Допущение: да.)
- `ReadSourceRequest.job_id`: используется только для `purpose=index` (ML); Routing его не передаёт.
- Есть ли у файла с кодировкой не UTF-8 / бинарного файла отдельный признак? (Сейчас проверяется только
  NUL-байт в тексте.)

### ML Service — `RagSearchRequest`, `RagFragmentDTO`, `CompressRequest/Response` (M01, M02)
- `RagSearchRequest.max_tokens`: значения нет в `mvp-settings.json`. (Сейчас в оркестраторе жёстко 2048.)
- `RagFragmentDTO`: поля релевантности (score) нет. (Допущение: фрагменты отсортированы по убыванию
  релевантности, поэтому при нехватке окна они убираются с конца.)
- `CompressResponse.fragments[].text`: может ли быть пустой строкой? Можно ли менять разметку
  `[Reference …]`? (Сейчас принимается любой текст при совпадении ID и порядка.)
- `mvp-settings.compression.all_text_roles = true`: противоречит требованию не менять обязательное молча
  (FR-CTX-006, M02 «только допустимые фрагменты»). **Сейчас сжимаются только история и RAG.** Нужно
  решение архитектора.

### DLP Adapter — `MaskResultDTO`, `DlpStatsDTO`, `RestoreResultDTO` (D01, D02)
- Формат плейсхолдеров у настоящего DLP (в моке `<EMAIL_1>`). От него зависит, как модель видит метки
  и как распознаются «повреждённые» метки при Restore.
- `DlpStatsDTO.entity_counts`: ключи (типы сущностей) не перечислены. `triggered_rule_ids`: формат ID
  правил не определён.
- `MaskResultDTO.expires_at`: должен покрывать `deadline_at` запроса (иначе `DLP_TTL_INSUFFICIENT`).
  Как долго карта живёт после `deadline_at`, неизвестно.
- `RestoreResultDTO.restored_count`: считаются вхождения или уникальные метки? (Не используется в логике.)
- Нужно ли передавать в Backend `entity_counts` для сценария «Срабатывание DLP, уведомление и
  расследование»? (Сейчас передаётся всё `statistics` целиком, без карты замен; уведомлений и
  расследования на первой неделе нет.)

## Как проверить

```bash
python -m pytest -v
python demo/run_demo.py
```

Тестам нужна папка `Разбивка на микросервисы/Разбивка на микросервисы/C-03_Routing_Service/` в корне
репозитория (её распаковывают из архива в чате, в git она не хранится).
