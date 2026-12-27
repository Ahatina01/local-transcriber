# Локальная расшифровка для Windows

Программа превращает русскую речь из аудио и видео в текст. Она сохраняет TXT, Markdown и субтитры SRT с таймкодами.

1. Скачайте `LocalTranscriber.exe` для Windows x64 со страницы [релизов](https://github.com/Ahatina01/local-transcriber/releases).
2. Запустите EXE двойным кликом. При первом запуске нажмите **Скачать и открыть приложение**. Модель занимает 1,62 ГБ. Этот шаг требует интернета. После установки повторная загрузка не нужна.
3. Перетащите файл в открывшуюся вкладку. Результат появится на экране и сохранится автоматически.

Python, Ollama и учётная запись для расшифровки не нужны. Поддерживаются WAV, MP3, OGG/Opus, FLAC, M4A, MP4, MKV, MOV, AVI и WebM. Ограничение на входной файл — 512 МиБ. Для больших видео сохраните звуковую дорожку в MP3. Из видео обрабатывается звук.

Результаты находятся в `%LOCALAPPDATA%\LocalTranscriber\results`. Кнопки в интерфейсе скачивают копии. Нажмите **Закрыть программу**, чтобы остановить локальный сервис. При ошибке запуска журналы можно найти в `%LOCALAPPDATA%\LocalTranscriber\logs`.

Если приложение обнаружит установленную локальную Ollama с текстовыми моделями, появится выбор модели для конспекта. По умолчанию сохраняется только расшифровка. В режиме конспекта Ollama получает текст по адресу `127.0.0.1` с отключёнными облачными функциями. Готовая расшифровка сохраняется, даже если конспект не удался.

## Как собирается

На Windows x64 с Python 3.12.13 выполните:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
.\.venv\Scripts\python.exe -m unittest discover
.\.venv\Scripts\python.exe build_windows.py
.\.venv\Scripts\python.exe smoke_windows.py dist/LocalTranscriber.exe --download-model
```

Сборка сохраняется в `dist/LocalTranscriber.exe`. GitHub Actions выполняет тот же сценарий на Windows и прикладывает EXE к запуску workflow. Для локального теста с готовой моделью передайте `--model ПАПКА` вместо `--download-model`.

Модель [Whisper large-v3 Turbo в формате CTranslate2](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo) закреплена на конкретной ревизии. Загрузчик проверяет SHA-256 весов. На Windows используется CPU INT8, до восьми потоков. Поддержка CUDA и ускорение на Radeon в эту сборку не входят.

[Результаты проверки и ограничения](docs/RELEASE.md)
