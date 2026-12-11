# J.A.R.V.I.S. — локальный голосовой ассистент

> **Нативный inference пока не готов к ответам модели.** `neural_runtime/` — отдельный C++20 фундамент с C ABI, tensor storage/kernels и начальными AVX2/FMA fast paths для матричных операций. Он пока не загружает исполняемую модель, не токенизирует текст и не генерирует ответы.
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

### Веб-поиск и чтение страниц

- `Поищи в интернете <запрос>` / `search the web for <query>` — до трёх заголовков, сниппетов и ссылок.
- `Прочитай страницу <HTTPS URL>` / `read <HTTPS URL>` — извлечённый текст страницы (до 1 200 символов в ответе) и исходная ссылка; это не AI-пересказ.
- Эти команды отправляют поисковый запрос в DuckDuckGo и обращаются к указанным публичным HTTPS-страницам — веб-функции не работают офлайн. Fetch отклоняет локальные/непубличные адреса, небезопасные схемы и перенаправления.
- Зарегистрированы только read-only `web_search` и `web_fetch`: запуск команд, запись файлов и другие side effects не добавлены. Web chat показывает, когда команда обращается к интернету.

### Настройки LLM

`config.json` задаёт `backend` (`auto`, `ollama` или `transformers`), `model`, `hf_model`, `language` и параметры генерации. При `auto` приложение предпочитает доступную локальную Ollama-модель; при её отсутствии выбирает Transformers. Transformers может скачать заданную модель при первом запуске, если её нет в кэше. Это legacy-путь и не часть нативного runtime.

## Нативный runtime

Реализация не зависит от готового inference framework. Сейчас в `neural_runtime/` есть C++20 shared library, C ABI v1, F32/BF16 tensor storage и views, scalar reference ops, условные AVX2/FMA `matmul`/`linear`, CPU/OS feature detection, Safetensors mmap reader, базовый Qwen3 config parser, проверка метаданных/shape для single- и sharded-checkpoint и загрузка валидированных F32/BF16 весов в собственные tensor storage с учётом memory budget. Проверки checkpoint используют synthetic fixtures; официальный Qwen3 checkpoint в этой среде не проверен.

Сборка и тесты требуют CMake 3.20+, C++20 compiler и C compiler:

```sh
cmake -S neural_runtime -B neural_runtime/build -DCMAKE_BUILD_TYPE=Release
cmake --build neural_runtime/build --parallel
ctest --test-dir neural_runtime/build --output-on-failure
```

Подробности — в [`neural_runtime/BUILD.md`](neural_runtime/BUILD.md), а ограничения CPU fast paths — в [`neural_runtime/CPU_BACKEND.md`](neural_runtime/CPU_BACKEND.md). Release, Debug и ASan/UBSan сборки в текущей среде прошли по **5/5 CTest suites** каждая.

Не реализованы tokenizer/BPE и chat template, Transformer forward pass, KV cache, sampling, text generation, streaming, native integration в Python и model-level benchmarks. `model_loaded` остаётся `false`; скорость генерации и память модели не измерялись. См. [`neural_runtime/README.md`](neural_runtime/README.md) и [`neural_runtime/ARCHITECTURE.md`](neural_runtime/ARCHITECTURE.md) для stage status.

Есть необязательный synthetic microbenchmark только для матричных kernels: `-DJARVIS_BUILD_BENCHMARKS=ON`. Один sandbox run дал около **8.18×** для matmul и **7.85×** для linear относительно scalar reference на выбранных F32 shapes. Это не результат model inference; полный замер и ограничения приведены в [`neural_runtime/BENCHMARKS.md`](neural_runtime/BENCHMARKS.md).
