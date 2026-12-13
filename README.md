# J.A.R.V.I.S. — локальный голосовой ассистент

> **Нативная генерация текста пока не готова для приложения.** Stage H5 добавляет экспериментальные API C ABI/Python bridge для закреплённого tokenizer/chat template и incremental text streaming поверх token-ID generator. Это не production-ready inference: происхождение предоставленных tokenizer assets от immutable revision и официальный checkpoint независимо не проверены, а Desktop/Web не направляют текстовые запросы через эти API. Python остаётся backend по умолчанию; `backend: native` — opt-in и никогда не переключается на fallback при ошибке.
>
> Python остаётся backend по умолчанию и сохраняет существующий выбор Ollama/Transformers. `backend: native` не переключается на Python при ошибке: текстовый запрос завершается явной диагностикой, пока не будут подтверждены tokenizer и production-модель. Synthetic fixtures используются только в изолированных тестах.

## Python-приложение

Нужны Python 3.10+ и зависимости из `requirements.txt`. Для рекомендуемого LLM-бэкенда установите [Ollama](https://ollama.com) и модель:

```sh
ollama pull qwen3:0.6b
pip install -r requirements.txt
python setup_assets.py
python setup_assets.py --verify
python desktop/run.py
```

Голосовые ассеты закрепляются в корневом `assets.lock.json`, а не скачиваются при запуске приложения. В этой ревизии bootstrap блокирован: lock намеренно не содержит активных размеров или хешей, пока исходные байты Vosk/Piper и выбранные `MODEL_CARD` не будут получены из официальных источников и проверены. Поэтому `setup_assets.py` и Release-сборка сейчас завершаются fail-closed; не подставляйте хеши вручную. Подробности, восемь строк происхождения и аудит лицензий: [`docs/ASSET_PROVENANCE.md`](docs/ASSET_PROVENANCE.md). Обычный запуск приложения не скачивает ассеты и остаётся офлайн, если локальные модели уже установлены.

`setup_assets.py` скачивает голосовые ассеты Vosk и Piper только после активации проверенного lock; `--verify` работает офлайн и никогда не скачивает файлы. Доступны и другие режимы:

```sh
python desktop/run.py --no-tray  # голос без системного трея
python desktop/run.py --text     # текстовый чат в терминале
python desktop/run.py --lang en  # английский интерфейс
python webapp/server.py          # браузерный чат, по умолчанию порт 8000
```

В голосовом режиме скажите «Джарвис», затем команду; «хватит» возвращает ассистента в ожидание. Время и дата обрабатываются локально; прогноз погоды запрашивается у `wttr.in`. Автоматическое открытие сайтов ограничено заранее перечисленными алиасами в `desktop/skills.py`.

### Установщики, CI и обновления

GitHub Actions запускает Python-тесты и Release-сборку нативного C++20 runtime на Linux и Windows при каждом push и для pull request. Публикация тега `vMAJOR.MINOR.PATCH` собирает и прикрепляет к GitHub Release:

- Windows x64 установщик `JARVIS-<версия>-windows-x64-setup.exe`;
- Debian-пакет `JARVIS-<версия>-linux-x64.deb` для Ubuntu 22.04+ и совместимых x86-64 систем;
- отдельный `.sha256` файл для каждого установщика.

Release workflow сначала скачивает голоса по активному lock, запускает офлайн `setup_assets.py --verify`, а затем повторно проверяет ассеты перед PyInstaller; Piper `MODEL_CARD` включаются рядом с каждой моделью. Сейчас manifest заблокирован, поэтому новые release bundles не собираются до завершения provenance/hash bootstrap и отдельного maintainer review лицензий. Windows-установщик также содержит PortAudio, собранный из закреплённого исходного архива. Ollama и LLM-модель не входят в установщик: для ответов модели установите Ollama и выполните `ollama pull qwen3:0.6b`. Изменения публикуются из соответствующего раздела [`CHANGELOG.md`](CHANGELOG.md); без версии, совпадающей с `VERSION`, релиз не собирается.

При запуске голосового приложения проверка последнего стабильного релиза выполняется в фоне. Если найдено обновление, появляется полноэкранное уведомление по центру; кнопка открытия ведёт на страницу релиза, а «Позже» или `Esc` закрывает его. Приложение не скачивает и не устанавливает обновления без подтверждения. При ошибке сети запуск продолжается. При запуске из исходников в Linux для окна уведомления нужен системный Tkinter (обычно пакет `python3-tk`); установщики уже включают его.

Чтобы собрать настольное приложение локально, установите зависимости и ассеты, затем запустите `python tools/build_desktop.py`. Для Windows также нужен CMake: скрипт скачивает и проверяет закреплённый архив PortAudio, собирает DLL и включает её в bundle. Для создания Linux `.deb` дополнительно выполните `python tools/package_linux_deb.py --version "$(cat VERSION)"`; Windows setup собирается скриптом Inno Setup `packaging/windows/JARVIS.iss`.

### Веб-поиск и чтение страниц

- `Поищи в интернете <запрос>` / `search the web for <query>` — до трёх заголовков, сниппетов и ссылок.
- `Прочитай страницу <HTTPS URL>` / `read <HTTPS URL>` — извлечённый текст страницы (до 1 200 символов в ответе) и исходная ссылка; это не AI-пересказ.
- Эти команды отправляют поисковый запрос в DuckDuckGo и обращаются к указанным публичным HTTPS-страницам — веб-функции не работают офлайн. Fetch отклоняет локальные/непубличные адреса, небезопасные схемы и перенаправления.
- Зарегистрированы только read-only `web_search` и `web_fetch`: запуск команд, запись файлов и другие side effects не добавлены. Web chat показывает, когда команда обращается к интернету.

### Настройки LLM

`config.json` задаёт `backend`, `python_provider`, модель Ollama/Transformers и параметры генерации. Значение по умолчанию `auto` сохраняет прежний Python-маршрут: сначала доступная локальная Ollama, затем Transformers. Для явного Python используйте `backend: "python"` и `python_provider: "auto" | "ollama" | "transformers"`; старые `backend: "ollama"` и `"transformers"` продолжают работать.

`backend: "native"` выбирает только экспериментальный Native adapter и никогда не делает fallback. `native_library` может указать собранную shared library, `native_model_path` — абсолютный локальный путь к checkpoint, а `native_memory_limit_bytes` — бюджет runtime. Библиотека и модель не загружаются и не скачиваются приложением автоматически; пустой путь оставлен намеренно. Внутренний developer API поддерживает поток token ID и отмену отдельного request ID. H5 также добавляет экспериментальный локальный tokenizer/template и API декодирования текста, но app text/chat остаётся недоступен: immutable provenance tokenizer assets и официальный checkpoint не проверены независимо. Подробности — [`docs/BACKENDS.md`](docs/BACKENDS.md).

## Нативный runtime и интеграция бэкендов

`neural_runtime/` содержит C++20 Tensor/CPU runtime, закреплённые Qwen3 tokenizer/template, Transformer operations, H1 full-model token-ID execution и H2 runtime ABI v1/inference API v1. H4 добавляет приватный KV cache для incremental greedy token-ID генерации, кооперативную отмену, статусы, memory telemetry и concurrency guarantees. H5 подключает tokenizer/template к экспериментальному C ABI/Python bridge и добавляет incremental UTF-8 text streaming поверх генератора. `NativeBackendAdapter` и `JarvisBrain` по-прежнему предоставляют только явные token-ID API; Desktop/Web текстовый request path не меняется.

`PythonBackendAdapter` сохраняет прежние пути Ollama/Transformers и остаётся backend по умолчанию. `NativeBackendAdapter` работает поверх существующего bridge и сообщает готовность runtime/ABI/модели; он не направляет application text через экспериментальный H5 API. Desktop и Web используют один выбор `JarvisBrain`; Web health сообщает выбранную identity/readiness и runtime diagnostics, а chat отличает local skill от AI executor. Явный `backend: native` никогда не переключается на Python при ошибке.

Официальный checkpoint `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca` не приобретался и не валидировался. Локальный checkpoint может быть структурно проверен через developer token-ID API, но не считается production-моделью. H5 local tokenizer files проходят хэш/структурные проверки и независимые reference-golden тесты, но происхождение каждого файла, в частности `tokenizer.json`, от immutable revision ещё не подтверждено. Поэтому Native application text generation недоступна, а обычные chat-запросы не загружают синтетические тестовые фикстуры. Подробнее — [`docs/BACKENDS.md`](docs/BACKENDS.md) и [`neural_runtime/INFERENCE.md`](neural_runtime/INFERENCE.md).

To build/test the native runtime without downloading assets, keep the optional tokenizer integration test enabled but allow it to skip when local pinned assets are absent:

```sh
cmake -S neural_runtime -B neural_runtime/build -DCMAKE_BUILD_TYPE=Debug \
  -DJARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=OFF
cmake --build neural_runtime/build --parallel
ctest --test-dir neural_runtime/build --output-on-failure
```

Проверки Stage H5 в этой среде: Debug CTest — **14/14**, полный Python suite — **130/130**, выбранные Ruff correctness checks и Python compile checks прошли. Release и sanitizer-проверки после H5 не запускались. Локальные tokenizer assets прошли offline-проверку размеров/SHA-256, asset-backed tokenizer/reference-golden test выполнился без skip, но immutable provenance всех предоставленных файлов ещё не подтверждён. Это синтетические/unit-проверки, а не валидация официальных весов или production-модели. История H3, команды и точные ограничения описаны в [`neural_runtime/BUILD.md`](neural_runtime/BUILD.md).
