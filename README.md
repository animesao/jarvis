# J.A.R.V.I.S. — локальный голосовой ассистент

> **Статус нативного inference: в разработке, не готов к ответам модели.** В этом репозитории добавлен самостоятельный C++20 фундамент (C ABI, scalar tensor storage/kernels), но пока нет загрузчика модели, токенизатора, Transformer, KV cache или генерации. Не выдавайте этот этап за рабочий Native Inference Engine.
>
> Существующее Python-приложение пока сохраняет прежний LLM-путь в `brain.py` (Ollama/Transformers). Он не является частью `neural_runtime` и будет удалён при интеграции нативного движка после появления реальной генерации. Приложение не переключено на пустой runtime и не подменяет ответы фиктивными.

## Что есть сейчас

- Голосовой интерфейс: Vosk, wake/stop words, Piper, desktop tray.
- Web chat и локальные навыки времени/даты/погоды/сайтов.
- Новый отдельный `neural_runtime/`: C++20 shared library, версия C ABI 1, aligned F32/BF16 tensor storage, views/transpose/reshape, scalar `matmul`, broadcast elementwise ops, `SiLU`, `RMSNorm`, reductions/softmax, Safetensors mmap reader with index/shard metadata validation, basic Qwen3 config and tensor-shape checks, memory accounting и CPU capability detection.
- Тесты нового native слоя: C++ unit tests и C-only ABI smoke test.

Реализация не зависит от готового inference framework. Однако native runtime сейчас **не может загрузить Qwen3 или генерировать текст**. В репозитории также нет модели и официальных tokenizer/model files.

## Сборка native foundation

Нужны CMake 3.20+, C++20 compiler и C compiler. В проекте нет внешних библиотек для математики или inference.

```sh
cmake -S neural_runtime -B neural_runtime/build -DCMAKE_BUILD_TYPE=Release
cmake --build neural_runtime/build --parallel
ctest --test-dir neural_runtime/build --output-on-failure
```

Подробности и точные команды: [`neural_runtime/BUILD.md`](neural_runtime/BUILD.md). Сборка/CTest проверены CMake 4.5.1 и GCC/G++ 12.2; отдельно проверена прямая компиляция.

## Python-приложение (legacy integration)

Для аудио и tray:

```sh
pip install -r requirements.txt
python setup_assets.py
python desktop/run.py
```

Также доступны `python desktop/run.py --text`, `python desktop/run.py --no-tray` и `python webapp/server.py`. До Stage K Python LLM provider остаётся прежним и может обращаться к своему legacy backend. Эти команды не означают, что нативный движок уже подключён. При отсутствии legacy-модели не следует считать результат нативной генерацией.

## Архитектура и статус

- Stage A — аудит существующего приложения и точек интеграции: [`neural_runtime/docs/REPOSITORY_AUDIT.md`](neural_runtime/docs/REPOSITORY_AUDIT.md).
- Stage B — начальный C++/CMake/C ABI и resource foundation.
- Stage C — частичный scalar tensor engine и численные unit tests.
- Safetensors single/sharded metadata validation, базовый Qwen3 config parser и config-derived проверка обязательных tensor names/shapes реализованы на synthetic fixtures; официальный checkpoint не проверен, а weights не загружаются в inference model. BPE/chat template, Transformer, KV cache, AVX2, streaming, Python bridge и интеграция — **не реализованы**.
- Runtime status честно возвращает `model_loaded: false`; скорость генерации и потребление памяти модели не измерялись.

См. [`neural_runtime/README.md`](neural_runtime/README.md) и [`neural_runtime/ARCHITECTURE.md`](neural_runtime/ARCHITECTURE.md) для точного перечня готового и незавершённого.
