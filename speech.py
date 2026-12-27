"""Decode local media in bounded blocks and keep absolute subtitle times."""
from itertools import chain
import os

SAMPLE_RATE = 16000
BLOCK_SECONDS = 90

def audio_blocks(path, seconds=BLOCK_SECONDS):
    import av
    import numpy as np
    resampler = av.AudioResampler(format='s16', layout='mono', rate=SAMPLE_RATE)
    limit = seconds * SAMPLE_RATE
    pending = np.empty(limit, dtype=np.int16)
    filled = offset = 0

    def frames(container):
        for frame in container.decode(audio=0):
            frame.pts = None
            yield from resampler.resample(frame)
        yield from resampler.resample(None)

    try:
        # File object and whitelists prevent playlists and network protocols.
        with open(path, 'rb') as source, av.open(source, mode='r', options={
            'protocol_whitelist':'file,pipe',
            'format_whitelist':'ogg,mp3,wav,mov,flac,matroska,webm,avi',
        }) as container:
            if not container.streams.audio:
                raise ValueError('В файле нет звуковой дорожки.')
            stream = container.streams.audio[0]
            duration = float(stream.duration * stream.time_base) if stream.duration else (container.duration or 0) / av.time_base
            for converted in frames(container):
                samples = converted.to_ndarray().reshape(-1)
                while len(samples):
                    count = min(limit - filled, len(samples))
                    pending[filled:filled + count] = samples[:count]
                    filled += count
                    samples = samples[count:]
                    if filled == limit:
                        # Prefer a quiet 200 ms interval in the final 4 s.
                        # If speech is continuous, cut at the block limit.
                        frame = SAMPLE_RATE // 5
                        tail = pending[max(0,limit-20*frame):]
                        usable = len(tail) // frame * frame
                        cut = limit
                        if usable:
                            energy = np.abs(tail[:usable].astype(np.int32)).reshape(-1,frame).mean(axis=1)
                            quiet = int(energy.argmin())
                            if energy[quiet] < 180:
                                cut = limit - len(tail) + quiet * frame + frame//2
                        yield offset, pending[:cut].astype(np.float32)/32768, duration
                        offset += cut
                        filled -= cut
                        pending[:filled] = pending[cut:limit].copy()
            if filled:
                yield offset, pending[:filled].astype(np.float32)/32768, duration
    except (av.error.FFmpegError, IndexError) as error:
        raise ValueError('Не удалось прочитать аудио: файл повреждён или имеет неподдерживаемый формат.') from error

def recognize(path, model_path, progress):
    from faster_whisper import WhisperModel
    blocks = audio_blocks(path)
    first = next(blocks, None)
    if first is None:
        return []
    progress('Загружаю речевую модель…', None)
    threads = min(8, max(1, (os.cpu_count() or 2)//2))
    model = WhisperModel(str(model_path), device='cpu', compute_type='int8',
                         cpu_threads=threads, num_workers=1, local_files_only=True)
    records = []
    for offset, samples, duration in chain((first,), blocks):
        start = offset / SAMPLE_RATE
        end = start + len(samples) / SAMPLE_RATE
        status = f'Распознаю {start:.0f}–{end:.0f} сек.'
        progress(status, min(.99, start/duration) if duration else None)
        segments, _ = model.transcribe(samples, language='ru', beam_size=3,
                                       vad_filter=True, condition_on_previous_text=False)
        for segment in segments:
            if segment.text.strip():
                records.append((start + segment.start, start + segment.end, segment.text.strip()))
            position = start + segment.end
            progress(f'Обработано {position:.0f} сек.', min(.99, position/duration) if duration else None)
        progress(f'Обработано {end:.0f} сек.', min(.99, end/duration) if duration else None)
    return records

def timestamp(seconds):
    minutes, remainder = divmod(max(0, round(seconds*1000)), 60000)
    hours, minutes = divmod(minutes, 60)
    secs, millis = divmod(remainder, 1000)
    return f'{hours:02}:{minutes:02}:{secs:02},{millis:03}'

def subtitle_text(segments):
    return ''.join(f'{index}\n{timestamp(start)} --> {timestamp(end)}\n{text}\n\n'
                   for index,(start,end,text) in enumerate(segments,1))
