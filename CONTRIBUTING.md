# Contributing to J.A.R.V.I.S.

Спасибо за интерес к проекту. J.A.R.V.I.S. — открытый локальный голосовой
ассистент: inference выполняется только собственным C++-ядром
`neural_runtime`, без Ollama, Transformers и облачных провайдеров.

## Как устроен проект

| Часть | Что это |
|---|---|
| `brain.py` | Общий оркестратор для Desktop и Web; единственный бэкенд — `native` |
| `ai_backends/` | Контракты, промпты и `NativeBackendAdapter` |
| `neural_runtime/` | C++20-движок Qwen3 (модель, токенизатор, C ABI) + Python bridge |
| `desktop/` | Микрофон, трей, STT/TTS, навыки, диагностика |
| `webapp/` | Локальный HTTP-UI поверх того же `brain.py` |
| `tools/` | Установка, сборка, упаковка, проверка provenance |
| `tests/` | Python-тесты; C++-тесты — в `neural_runtime/tests/` |

## Правила, которые нельзя нарушать

1. **Не ослабляйте readiness/provenance-гейты.** Флаги
   `tokenizer_assets_provenance_verified` и
   `official_qwen3_0_6b_checkpoint_validated` в `neural_runtime` остаются
   `false`, пока независимая проверка происхождения и реального чекпойнта
   не зафиксирована в документации. Локальное совпадение хэша само по себе
   не является доказательством происхождения.
2. **Не добавляйте fallback.** Если нативное ядро не готово, свободные
   вопросы честно завершаются диагностикой; навыки (время, погода, поиск)
   при этом продолжают работать.
3. **Не коммитьте веса и ассеты.** Checkpoint'ы, Vosk/Piper-модели и кэши
   (`assets/`, `.asset-cache/`, `models/`, `build/`) не входят в Git.
4. **Не добавляйте секреты и персональные данные.** Конфиги с локальными
   путями держите в пользовательском конфиге, а не в репозитории.
5. **Лицензии.** Собственный код — MIT (`LICENSE`). Сторонние движки и
   модели сохраняют свои условия; при изменении `assets.lock.json` обновляйте
   `docs/ASSET_PROVENANCE.md` и проверяйте `tests/test_distribution_licenses.py`.

## Окружение

- Python 3.11 (Windows/Linux).
- Для нативного ядра: CMake 3.20+ и компилятор C++20
  (GCC/Clang или Visual Studio Build Tools).
- Установка Python-зависимостей:

```bash
python3 -m tools.install_local
.venv/bin/python desktop/run.py --text
```

## Проверка перед PR

```bash
python3 -m compileall -q agent_tools.py brain.py setup_assets.py desktop webapp tools tests neural_runtime/bridge.py
python3 -m unittest discover -s tests -v
```

Нативное ядро (без обязательных токенизаторных ассетов):

```bash
cmake -S neural_runtime -B build/native -DCMAKE_BUILD_TYPE=Release \
  -DJARVIS_BUILD_TESTS=ON -DJARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=OFF
cmake --build build/native --parallel 2
ctest --test-dir build/native --output-on-failure
```

GitHub Actions прогоняет то же самое на Ubuntu и Windows
(`.github/workflows/ci.yml`). Один тест может пропускаться
(`jarvis_qwen3_tokenizer_integration_tests`) — только если локально не
установлены закреплённые токенизаторные ассеты.

## PR

- Одна тема на PR; описывайте, что изменилось и как проверено.
- Новые возможности inference — сначала через additive-расширение
  versioned C ABI (`struct_size`/`api_version`), затем bridge, затем
  адаптер. Не меняйте существующие поля ABI.
- Документируйте границы: синтетические фикстуры и mock-тесты не являются
  доказательством готовности реальной модели.

## Сообщения об ошибках

Используйте шаблон issue в репозитории. Уязвимости — только через
приватный канал из `SECURITY.md`, не через публичные issue.
