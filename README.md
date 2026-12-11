# J.A.R.V.I.S. — локальный голосовой ассистент

> **Нативный inference пока не готов к ответам модели.** `neural_runtime/` — отдельный C++20 фундамент с C ABI, Tensor Engine, начальными AVX2/FMA fast paths для матричных операций и теперь с отдельно вызываемым одним Qwen3 decoder layer. Для закреплённой ревизии Qwen3-0.6B также реализованы native tokenizer и chat-template renderer. Полная модель и генерация не готовы; runtime не собирает и не загружает полную inference-ready модель.
>
> Существующее Python-приложение продолжает использовать прежний LLM-путь из `brain.py` (Ollama или Transformers). Он не подключён к `neural_runtime`; отсутствие legacy-модели не означает, что inference уже реализован нативно.

## Python-приложение

Нужны Python 3.10+ и зависимости из `requirements.txt`. Для рекомендуемого LLM-бэкенда установите [Ollama](https://ollama.com) и модель:

```sh
ollama pull qwen3:0.6b
pip install -r requirements.txt
python setup_assets.py
python desktop/run.py
```

`setup_assets.py` скачивает голосовые ассеты Vosk и Piper. Доступны и другие режимы:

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

В релизные сборки включены приложение и офлайн-голоса Vosk/Piper; Windows-установщик также содержит PortAudio, собранный из закреплённого исходного архива. Ollama и LLM-модель не входят в установщик: для ответов модели установите Ollama и выполните `ollama pull qwen3:0.6b`. Изменения публикуются из соответствующего раздела [`CHANGELOG.md`](CHANGELOG.md); без версии, совпадающей с `VERSION`, релиз не собирается.

При запуске голосового приложения проверка последнего стабильного релиза выполняется в фоне. Если найдено обновление, появляется полноэкранное уведомление по центру; кнопка открытия ведёт на страницу релиза, а «Позже» или `Esc` закрывает его. Приложение не скачивает и не устанавливает обновления без подтверждения. При ошибке сети запуск продолжается. При запуске из исходников в Linux для окна уведомления нужен системный Tkinter (обычно пакет `python3-tk`); установщики уже включают его.

Чтобы собрать настольное приложение локально, установите зависимости и ассеты, затем запустите `python tools/build_desktop.py`. Для Windows также нужен CMake: скрипт скачивает и проверяет закреплённый архив PortAudio, собирает DLL и включает её в bundle. Для создания Linux `.deb` дополнительно выполните `python tools/package_linux_deb.py --version "$(cat VERSION)"`; Windows setup собирается скриптом Inno Setup `packaging/windows/JARVIS.iss`.

### Веб-поиск и чтение страниц

- `Поищи в интернете <запрос>` / `search the web for <query>` — до трёх заголовков, сниппетов и ссылок.
- `Прочитай страницу <HTTPS URL>` / `read <HTTPS URL>` — извлечённый текст страницы (до 1 200 символов в ответе) и исходная ссылка; это не AI-пересказ.
- Эти команды отправляют поисковый запрос в DuckDuckGo и обращаются к указанным публичным HTTPS-страницам — веб-функции не работают офлайн. Fetch отклоняет локальные/непубличные адреса, небезопасные схемы и перенаправления.
- Зарегистрированы только read-only `web_search` и `web_fetch`: запуск команд, запись файлов и другие side effects не добавлены. Web chat показывает, когда команда обращается к интернету.

### Настройки LLM

`config.json` задаёт `backend` (`auto`, `ollama` или `transformers`), `model`, `hf_model`, `language` и параметры генерации. При `auto` приложение предпочитает доступную локальную Ollama-модель; при её отсутствии выбирает Transformers. Transformers может скачать заданную модель при первом запуске, если её нет в кэше. Это legacy-путь и не часть нативного runtime.

## Нативный runtime

В `neural_runtime/` теперь реализованы C++20 Qwen3-0.6B tokenizer и совместимый renderer официального chat template для строго закреплённой ревизии `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`. Внедрены Unicode 14 NFC/UTF-8, фактическая byte-level pretokenization и 151 387 ranked BPE merges, special-token metadata, exact decode behavior и детерминированная сборка thinking/tool prompts без исполнения Jinja. Интеграционные тесты проверяют локальные официальные tokenizer assets и независимые ID/prompt-byte golden fixtures. Assets скачиваются в игнорируемый `models/qwen3/tokenizer/` и не коммитятся.

Stage G добавляет переиспользуемые native-операции (embedding lookup, rank-N projection, RMSNorm, RoPE, GQA, masked softmax, SwiGLU/MLP, residuals) и один отдельно вызываемый Qwen3 decoder layer поверх существующих `Qwen3Config`, `Qwen3Weights` и Tensor Engine. F32/BF16 веса и выходы сравниваются с закреплённой reference fixture из Hugging Face Transformers; слой тестируется на маленьком синтетическом checkpoint. Это не official-checkpoint validation и не полная модель: 28-layer execution, model-level embeddings/logits/generation, KV cache и inference API отсутствуют. C++20 shared library также содержит C ABI v1, F32/BF16 tensor storage/kernels, условные AVX2/FMA `matmul`/`linear` и Safetensors reader. C ABI не изменён, приложение не подключает native tokenizer или decoder, `model_loaded` остаётся `false`.

Сборка требует CMake 3.20+, C++20 compiler и C compiler. Для обязательной official-asset integration проверки сначала скачайте tokenizer files:

```sh
python3 tools/download_qwen3_tokenizer.py
cmake -S neural_runtime -B neural_runtime/build -DCMAKE_BUILD_TYPE=Release \
  -DJARVIS_REQUIRE_QWEN3_TOKENIZER_ASSETS=ON
cmake --build neural_runtime/build --parallel
ctest --test-dir neural_runtime/build --output-on-failure
```

Подробности — в [`neural_runtime/BUILD.md`](neural_runtime/BUILD.md), [`neural_runtime/TOKENIZER.md`](neural_runtime/TOKENIZER.md), [`neural_runtime/CHAT_TEMPLATE.md`](neural_runtime/CHAT_TEMPLATE.md), [`neural_runtime/TRANSFORMER.md`](neural_runtime/TRANSFORMER.md), [`neural_runtime/ATTENTION.md`](neural_runtime/ATTENTION.md) и [`neural_runtime/NUMERICAL_VALIDATION.md`](neural_runtime/NUMERICAL_VALIDATION.md). В этой Linux-среде Debug, Release и ASan/UBSan CTest прошли по **11/11 suites** каждый, с pinned tokenizer integration включённым.

Реализован один decoder layer, но не полный 28-layer Transformer, model-level embedding/logits path, KV cache, sampling, text generation, streaming, native app integration или inference benchmark. Опциональный tokenizer benchmark измеряет только standalone encode/decode и не заявляет преимущество над другой реализацией. Synthetic matrix-kernel benchmark остаётся отдельным; Stage G performance measurement не выполнялся. См. [`neural_runtime/README.md`](neural_runtime/README.md), [`neural_runtime/TRANSFORMER.md`](neural_runtime/TRANSFORMER.md), [`neural_runtime/ATTENTION.md`](neural_runtime/ATTENTION.md), [`neural_runtime/NUMERICAL_VALIDATION.md`](neural_runtime/NUMERICAL_VALIDATION.md) и [`neural_runtime/BENCHMARKS.md`](neural_runtime/BENCHMARKS.md).
