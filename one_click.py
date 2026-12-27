import ctypes
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

def main():
    root = Path(os.environ['LOCALAPPDATA']) / 'LocalTranscriber'
    root.mkdir(parents=True, exist_ok=True)
    payload = Path(__file__).parent
    fingerprint = (payload/'engine-id.txt').read_text(encoding='ascii').strip()
    if len(fingerprint)!=64 or any(c not in '0123456789abcdef' for c in fingerprint):
        raise ValueError('Повреждены данные сборки приложения.')
    target = root/('engine-'+fingerprint[:20])
    engine = target/'LocalTranscriber.exe'
    if not engine.is_file():
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            stage = Path(temporary)/'engine'
            with zipfile.ZipFile(Path(__file__).with_name('engine.zip')) as archive:
                archive.extractall(stage)
            try:
                stage.rename(target)
            except OSError:
                if not engine.is_file():
                    raise
    # Undo the frozen bootstrap's DLL search path before launching the engine.
    ctypes.windll.kernel32.SetDllDirectoryW(None)
    from settings import MODEL_NAME, complete_model
    sibling = Path(sys.executable).parent/'models'/MODEL_NAME
    env = os.environ.copy()
    if 'TRANSCRIBER_WHISPER' not in env and complete_model(sibling):
        env['TRANSCRIBER_WHISPER'] = str(sibling)
    return subprocess.run([str(engine)], cwd=root, env=env, creationflags=subprocess.CREATE_NO_WINDOW).returncode

if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as error:
        ctypes.windll.user32.MessageBoxW(0,str(error),'Локальная расшифровка — ошибка запуска',0x10)
        sys.exit(1)
