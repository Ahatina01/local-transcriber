"""Windows launcher. Downloads and native inference run in separate processes."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from contextlib import contextmanager
from settings import application_directory, complete_model, ollama_candidates, whisper_directory

ROOT = application_directory()
PORT = 8767
URL = f'http://127.0.0.1:{PORT}'
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def own_command():
    return [sys.executable] if getattr(sys,'frozen',False) else [sys.executable,str(Path(__file__).resolve())]

def fetch(url):
    with OPENER.open(url,timeout=2) as response:
        return response.read()

@contextmanager
def local_summary(log):
    """Use only a child owned by this application, with cloud mode disabled."""
    import core
    child = None
    models = []
    try:
        try:
            for executable, model_dir in ollama_candidates():
                if not executable.is_file() or not (model_dir/'manifests').is_dir():
                    continue
                with socket.socket() as reservation:
                    reservation.bind(('127.0.0.1',0))
                    host = f'127.0.0.1:{reservation.getsockname()[1]}'
                env = dict(os.environ, OLLAMA_MODELS=str(model_dir), OLLAMA_HOST=host,
                           OLLAMA_NO_CLOUD='1', OLLAMA_NOPRUNE='1', OLLAMA_KEEP_ALIVE='0',
                           OLLAMA_NUM_PARALLEL='1', OLLAMA_MAX_LOADED_MODELS='1')
                child = subprocess.Popen([str(executable),'serve'],env=env,stdout=log,stderr=log,
                                         creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                deadline = time.monotonic()+15
                while child.poll() is None and time.monotonic()<deadline:
                    try:
                        fetch(f'http://{host}/api/version')
                        core.OLLAMA = f'http://{host}'
                        models = core.local_models()
                        break
                    except OSError:
                        time.sleep(.25)
                break
        except (OSError,ValueError,RuntimeError) as error:
            log.write((f'Ollama: {error}\n').encode('utf-8'))
            log.flush()
        yield models
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()

def main():
    if len(sys.argv)>1 and sys.argv[1] == '--speech-worker':
        import speech_worker
        speech_worker.main(*sys.argv[2:])
        return 0
    if len(sys.argv)>1 and sys.argv[1] == '--setup-model':
        from setup_local import setup_window
        return 0 if setup_window(Path(sys.argv[2])) else 1
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/'logs').mkdir(exist_ok=True)
    log = (ROOT/'logs'/'launcher.log').open('a', encoding='utf-8', buffering=1)
    sys.stdout = sys.stderr = log
    try:
        if b'local-transcriber-stable' in fetch(URL):
            webbrowser.open(URL)
            return 0
        raise RuntimeError(f'Порт {PORT} занят другой программой.')
    except OSError:
        pass
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.CreateMutexW.argtypes = [ctypes.c_void_p,wintypes.BOOL,wintypes.LPCWSTR]
        kernel.CreateMutexW.restype = wintypes.HANDLE
        lock = kernel.CreateMutexW(None,False,'Local\\LocalTranscriberStable')
        if not lock:
            raise ctypes.WinError(ctypes.get_last_error())
        if ctypes.get_last_error() == 183:
            return 0
    model = whisper_directory(ROOT)
    if not complete_model(model):
        result = subprocess.run(own_command()+['--setup-model',str(model)],
                                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode:
            return result.returncode
    from server import make_server
    import threading
    with make_server(PORT) as httpd, (ROOT/'logs'/'ollama.log').open('ab') as ollama_log:
        # Discovery never blocks audio uploads or browser startup.
        stop = threading.Event()
        def summaries():
            with local_summary(ollama_log) as models:
                httpd.summary_models = models
                stop.wait()
        summary_thread = threading.Thread(target=summaries,daemon=True)
        if os.environ.get('TRANSCRIBER_DISABLE_SUMMARY') != '1':
            summary_thread.start()
        if os.environ.get('TRANSCRIBER_NO_BROWSER') != '1':
            webbrowser.open(URL)
        print(f'Ready: {URL}',flush=True)
        try:
            httpd.serve_forever()
        finally:
            stop.set()
            if summary_thread.is_alive():
                summary_thread.join(timeout=20)
    return 0

if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as error:
        import traceback
        traceback.print_exc()
        if sys.platform == 'win32' and '--speech-worker' not in sys.argv:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0,str(error),'Локальная расшифровка — ошибка запуска',0x10)
        sys.exit(1)
