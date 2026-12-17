# J.A.R.V.I.S. — локальный голосовой ассистент

> **Inference в приложении теперь выбирается только через собственное C++-ядро `neural_runtime`; Ollama, Transformers и облачный AI не являются runtime-путями и не используются как fallback.** Desktop и Web входят через общий `brain.py`. При этом Production-генерация пока намеренно закрыта: в checkout нет весов модели, путь к checkpoint/tokenizer пуст, а независимые provenance/readiness-гейты остаются `false`. Поэтому свободный вопрос сейчас завершится честной диагностикой, а не ответом другой моделью. Одного подключения API или синтетической фикстуры недостаточно, чтобы объявить inference готовым.

## Запуск

Нужны Python 3.10+ и зависимости из `requirements.txt`. Локальную shared library `neural_runtime` необходимо собрать CMake (3.20+) или задать в конфигурации `native_library`/переменной `JARVIS_NATIVE_LIBRARY`. Модельные файлы приложением не скачиваются. Пока проверенная модель отсутствует, голосовой/UI-каркас и быстрые навыки доступны, но свободные вопросы не генерируются.

```sh
pip install -r requirements.txt
python setup_assets.py --verify
python desktop/run.py
```

Режимы приложения:

```sh
python desktop/run.py --no-tray  # голос без системного трея
python desktop/run.py --text     # текстовый чат в терминале
python desktop/run.py --lang en  # английский интерфейс
python webapp/server.py          # адаптивный браузерный UI на порту 8000
```

Скажите «Джарвис»: приложение подаст сигнал и подтвердит «Слушаю вас, сэр», затем начнёт принимать вопрос. «Хватит» возвращает его в ожидание wake-word. Эти элементы интерфейса и голосового поведения отделены от готовности LLM и сохраняются при недоступном checkpoint.

Время, дата и день недели обрабатываются локально. Погода использует интернет; явные команды поиска и чтения публичной HTTPS-страницы используют read-only `web_search`/`web_fetch`. Desktop может открыть сайт только по фиксированному allowlist. Навык автоматически перехватывает совпадающие команды до вызова brain; свободный вопрос предназначен только для `neural_runtime`. Содержимое страниц считается недоверенными данными.

Веб-интерфейс сохраняет RU/EN, J.A.R.V.I.S.-стилизацию и мобильную адаптацию. `/api/health` показывает readiness ядра; быстрые навыки не зависят от готовности генерации. Поиск, чтение страниц и погода явно обращаются к интернету, inference-запросы — только к локальному ядру.

## Конфигурация модели и ядра

`config.json` и пользовательский конфиг Desktop используют те же поля; отдельных backend-переключателей для Web и Desktop нет. Сейчас backend фиксирован как `native`, другие значения (`python`, `ollama`, `transformers`, `auto`) отвергаются:

- `native_library` — абсолютный путь к локальной shared library; пустое значение ищет библиотеку рядом с приложением либо локальную staging-копию `build/native-runtime-package/` в source checkout. Для разработки также поддерживается `JARVIS_NATIVE_LIBRARY`.
- `native_model_path` — абсолютный путь к локальному checkpoint Qwen3.
- `native_tokenizer_path` — абсолютный путь к закреплённым локальным tokenizer assets.
- `native_model_id` и `native_checkpoint_artifact_manifest` задают ожидаемую идентичность/lock; `native_memory_limit_bytes` ограничивает память runtime.
- `max_new_tokens` задаёт верхнюю границу генерации; `native_stop_sequences` — необязательный список UTF-8 строк, которые native text stream подавляет и использует для ранней остановки.

Пути к модели и tokenizer оставлены пустыми намеренно. Offline intake verifier сравнивает локальные байты с указанным pin, но совпадение размера и digest само по себе не подтверждает upstream provenance или пригодность реальной модели. Не подменяйте модель фикстурой и не ослабляйте gates.

`brain.py` принимает все свободные вопросы только в `NativeBackendAdapter`. Когда gates будут пройдены, adapter соберёт системный prompt и историю через native chat template, получит UTF-8 chunks от `neural_runtime` и закроет generation handle. Сейчас `text_generation_ready=false`, потому что официальные веса и проверенное происхождение tokenizer assets отсутствуют. Чат вернёт соответствующую ошибку, без переключения на сторонний runtime.

## Сборка и поставка

CMake 3.20+ нужен для `neural_runtime`. Только собрать библиотеку и проверить ABI, не загружая модель, можно так:

```sh
python tools/build_desktop.py --native-only
```

Для Desktop release `tools/build_desktop.py` собирает `jarvis_native` в Release, выполняет ABI/runtime smoke test без checkpoint и помещает библиотеку рядом с Python bridge внутри PyInstaller bundle. Inno Setup и `.deb` упаковывают тот же bundle. Release не включает и не скачивает LLM-веса/tokenizer: модельные артефакты остаются управляемыми локальными путями.

Полная C++-проверка без обязательных tokenizer assets:

```sh
cmake -S neural_runtime -B build/native -DCMAKE_BUILD_TYPE=Release \
  -DJARVIS_BUILD_TESTS=ON -DJARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=OFF
cmake --build build/native --parallel 2
ctest --test-dir build/native --output-on-failure
```

GitHub Actions также собирает C++ runtime для Linux/Windows и проверяет пакетируемую shared library. Установщики требуют голосовые Vosk/Piper assets. На текущем checkout их asset lock остаётся fail-closed до завершения отдельной проверки происхождения/лицензий; это блокирует production release независимо от состояния LLM.

В Windows setup используется `packaging/windows/JARVIS.iss`, для Linux `.deb` — `tools/package_linux_deb.py`. В релиз также входят офлайн распознавание/озвучка, tray и веб-ресурсы, но отсутствие LLM-весов не маскируется установкой Ollama.

Подробные readiness-гейты, ограничения реализации и отчёты проверки: [`docs/BACKENDS.md`](docs/BACKENDS.md), [`neural_runtime/APPLICATION_INTEGRATION.md`](neural_runtime/APPLICATION_INTEGRATION.md), [`neural_runtime/QWEN3_MODEL.md`](neural_runtime/QWEN3_MODEL.md) и [`neural_runtime/BUILD.md`](neural_runtime/BUILD.md).

## Лицензия

Собственный исходный код J.A.R.V.I.S. распространяется по MIT License (`LICENSE`). Сторонние зависимости, движки и модели сохраняют собственные условия. В частности, release-зависимость `piper-tts==1.9.0` указывает лицензию GPL-3.0-or-later, а файлы голосовых моделей имеют отдельные условия.

MIT не перелицензирует Piper и не означает, что сборка с ним распространяется только по MIT. При включении Piper в установщик необходимо выполнить применимые требования GPL — в том числе обеспечить требуемые лицензионные notices и Corresponding Source; точные обязанности для способа интеграции надо проверить отдельно. Это не меняет автоматически лицензию собственного исходного кода J.A.R.V.I.S., но до подготовки GPL-материалов или исключения Piper выпуск такого установщика не готов. Условия выбранных голосов и результаты проверки assets описаны в [`docs/ASSET_PROVENANCE.md`](docs/ASSET_PROVENANCE.md).
