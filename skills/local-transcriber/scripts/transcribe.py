#!/usr/bin/env python3
"""Local Whisper audio/video transcription; optionally reuses Ahatina01/local-transcriber.

No automatic model downloads. Use an existing faster-whisper model directory,
or the upstream repository with its own model folder and installed dependencies.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

MEDIA = {'.mp4', '.mkv', '.mov', '.avi', '.webm', '.ogg', '.opus', '.mp3', '.wav', '.flac', '.m4a', '.oga'}


def ensure_input(path: Path) -> None:
    if not path.is_file():
        raise ValueError(f'Не найден файл: {path}')
    if path.suffix.lower() not in MEDIA:
        raise ValueError('Нужен локальный аудио- или видеофайл; TXT передавай в local-ollama-summary')
    if path.stat().st_size == 0:
        raise ValueError('Пустой медиафайл')


def stamp(seconds: float, *, srt: bool = False) -> str:
    milliseconds = max(0, int(round(seconds * 1000)))
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    mins, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1000)
    return f'{hours:02d}:{mins:02d}:{secs:02d}{"," if srt else "."}{milliseconds:03d}'


def available_model(path: Path) -> bool:
    return path.is_dir() and (path / 'model.bin').is_file()


def decode_media(media: Path):
    """Decode with the installed PyAV, including releases without metadata_errors."""
    import av
    from faster_whisper.audio import decode_audio
    try:
        return decode_audio(str(media))
    except TypeError as exc:
        if 'metadata_errors' not in str(exc):
            raise
    original_open = av.open
    def compatible_open(*args, **kwargs):
        kwargs.pop('metadata_errors', None)
        return original_open(*args, **kwargs)
    av.open = compatible_open
    try:
        return decode_audio(str(media))
    finally:
        av.open = original_open


def run_faster_whisper(media: Path, model_dir: Path, language: str,
                       cpu_threads: int = 4, beam_size: int = 5) -> list[dict]:
    # Follows offline faster-whisper strategy in upstream local-transcriber/core.py,
    # but preserves segment times that are otherwise dropped by upstream core.
    from faster_whisper import WhisperModel
    audio = decode_media(media)
    model = WhisperModel(str(model_dir), device='cpu', compute_type='int8', cpu_threads=cpu_threads,
                         num_workers=1, local_files_only=True)
    segments, _info = model.transcribe(audio, language=language, beam_size=beam_size,
                                       vad_filter=True, condition_on_previous_text=False)
    return [{'start': round(x.start, 3), 'end': round(x.end, 3), 'text': x.text.strip()}
            for x in segments if x.text.strip()]


def run_upstream(media: Path, repo: Path) -> list[dict]:
    if not (repo / 'core.py').is_file():
        raise ValueError(f'В папке {repo} нет core.py исходного local-transcriber')
    if not available_model(repo / 'models' / 'whisper-large-v3'):
        raise ValueError('В исходном local-transcriber отсутствует models/whisper-large-v3/model.bin')
    # Isolated process: importing core.py installs a global Python audit hook.
    snippet = ('import sys; sys.path.insert(0,sys.argv[1]); '
               'import core; print(core.transcribe(sys.argv[2]))')
    result = subprocess.run([sys.executable, '-c', snippet, str(repo.resolve()), str(media.resolve())],
                            capture_output=True, text=True, encoding='utf-8', errors='replace')
    if result.returncode:
        raise RuntimeError(f'Ошибка локального transcriber: {result.stderr.strip()[:1800]}')
    return [{'start': None, 'end': None, 'text': line.strip()}
            for line in result.stdout.splitlines() if line.strip()]


def save_results(segments: list[dict], output_dir: Path, source: Path) -> dict[str, str]:
    if not segments:
        raise RuntimeError('Whisper не распознал речь. Проверь аудиодорожку.')
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = output_dir / 'transcript.txt'
    indexed = output_dir / 'transcript_timestamps.md'
    raw.write_text('\n'.join(x['text'] for x in segments) + '\n', encoding='utf-8')
    lines = ['# Расшифровка', '', f'Источник: `{source.name}`', '']
    for x in segments:
        if x['start'] is None:
            lines.append(x['text'])
        else:
            lines.append(f"[{stamp(x['start'])}–{stamp(x['end'])}] {x['text']}")
    indexed.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    result = {'transcript': str(raw), 'timestamps': str(indexed)}
    if segments[0]['start'] is not None:
        srt = output_dir / 'transcript.srt'
        blocks = []
        for i, seg in enumerate(segments, 1):
            blocks.append(f"{i}\n{stamp(seg['start'], srt=True)} --> {stamp(seg['end'], srt=True)}\n{seg['text']}")
        srt.write_text('\n\n'.join(blocks) + '\n', encoding='utf-8')
        result['subtitles'] = str(srt)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Офлайн-распознавание аудио/видео через faster-whisper')
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--backend', choices=('faster-whisper', 'upstream'), default='faster-whisper')
    parser.add_argument('--model-dir', type=Path, help='Путь к папке уже скачанной модели faster-whisper')
    parser.add_argument('--repo-dir', type=Path, help='Путь к исходному Ahatina01/local-transcriber')
    parser.add_argument('--language', default='ru')
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--beam-size', type=int, default=5)
    parser.add_argument('--fast', action='store_true', help='Use 8 CPU threads and greedy decoding')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--overwrite', action='store_true', help='Explicitly replace previous results')
    args = parser.parse_args(argv)
    try:
        ensure_input(args.input)
        if args.cpu_threads < 1 or args.beam_size < 1:
            raise ValueError('--cpu-threads and --beam-size must be positive')
        if args.fast:
            args.cpu_threads, args.beam_size = 8, 1
        if args.backend == 'faster-whisper':
            if args.model_dir is None or not available_model(args.model_dir):
                raise ValueError('Нужна локальная модель: --model-dir <папка с model.bin>. См. README.')
        elif args.repo_dir is None or not (args.repo_dir / 'core.py').is_file():
            raise ValueError('Для --backend upstream нужна папка --repo-dir с core.py')
        output = args.output_dir or args.input.parent / (args.input.stem + '_lecture')
        if not args.dry_run and (output / 'transcript.txt').exists() and not args.overwrite:
            raise ValueError(f'Результат уже существует: {output}. Используй --overwrite, если действительно хочешь заменить')
        if args.dry_run:
            print(json.dumps({'input': str(args.input), 'backend': args.backend, 'output': str(output),
                              'model_dir': str(args.model_dir or ''), 'repo_dir': str(args.repo_dir or ''),
                              'cpu_threads': args.cpu_threads, 'beam_size': args.beam_size}, ensure_ascii=False))
            return 0
        print('Распознавание может занять значительное время на CPU…', file=sys.stderr)
        segments = (run_faster_whisper(args.input, args.model_dir, args.language,
                                       args.cpu_threads, args.beam_size)
                    if args.backend == 'faster-whisper' else run_upstream(args.input, args.repo_dir))
        print(json.dumps(save_results(segments, output, args.input), ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f'ОШИБКА: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
