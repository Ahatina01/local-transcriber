"""Run native audio decoding and recognition outside the UI process."""
import json
from pathlib import Path
import subprocess
import sys
import time
import tempfile

def main(source, model, job):
    import core  # Installs the network guard before importing native audio libraries.
    from speech import recognize
    folder = Path(job)
    def progress(stage, fraction):
        (folder/'progress.json').write_text(json.dumps([stage,fraction]),encoding='utf-8')
    try:
        segments = recognize(source, model, progress)
        result = {'segments': segments}
    except Exception as error:
        result = {'error':str(error)}
    (folder/'result.json').write_text(json.dumps(result,ensure_ascii=False),encoding='utf-8')

def run(source, model, root, progress):
    command = [sys.executable]
    if not getattr(sys,'frozen',False):
        command.append(str(Path(__file__).with_name('launcher.py')))
    with tempfile.TemporaryDirectory(prefix='speech-',dir=root) as job:
        folder = Path(job)
        signal = folder/'progress.json'
        flags = getattr(subprocess,'CREATE_NO_WINDOW',0)
        with (root/'logs'/'speech.log').open('ab') as log:
            child = subprocess.Popen(command+['--speech-worker',str(source),str(model),job],
                                     stdout=log,stderr=log,creationflags=flags)
            last_progress = time.monotonic()
            previous = None
            try:
                while child.poll() is None:
                    try:
                        snapshot = signal.read_text(encoding='utf-8')
                        if snapshot != previous:
                            progress(*json.loads(snapshot))
                            previous = snapshot
                            last_progress = time.monotonic()
                    except (OSError,ValueError):
                        pass
                    if time.monotonic()-last_progress > 1200:
                        raise RuntimeError('Обработка не продвигается 20 минут. Попробуйте разбить запись на части.')
                    time.sleep(.25)
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait()
        if child.returncode or not (folder/'result.json').is_file():
            raise RuntimeError(f'Движок распознавания завершился с ошибкой ({child.returncode}). Интерфейс работает, можно выбрать другой файл.')
        result = json.loads((folder/'result.json').read_text(encoding='utf-8'))
        if 'error' in result:
            raise ValueError(result['error'])
        return result['segments']
