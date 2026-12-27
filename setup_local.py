"""Only the explicit first-run setup process opens public model URLs."""
import hashlib
from pathlib import Path
import shutil
import urllib.request
from urllib.error import HTTPError
from settings import MODEL_FILES, MODEL_BYTES, MODEL_REVISION, MODEL_SHA256, complete_model

SOURCE = 'https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo/resolve/' + MODEL_REVISION + '/'
def download(url, path, report, digest=None, expected_size=None):
    if path.is_file():
        return
    part = path.with_suffix(path.suffix + '.part')
    for attempt in range(3):
        try:
            offset = part.stat().st_size if part.exists() else 0
            if expected_size is not None and offset >= expected_size:
                with part.open('rb') as file:
                    valid = offset == expected_size and hashlib.file_digest(file,'sha256').hexdigest() == digest
                if valid:
                    part.replace(path)
                    return
                part.unlink()
                offset = 0
            headers = {'Range': f'bytes={offset}-'} if offset else {}
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=45) as response:
                append = offset and response.status == 206
                if append and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                    raise OSError('Сервер вернул неверный диапазон загрузки.')
                done = offset if append else 0
                total = done + int(response.headers.get('Content-Length', 0))
                with part.open('ab' if append else 'wb') as file:
                    while chunk := response.read(1024 * 1024):
                        file.write(chunk)
                        done += len(chunk)
                        report(f'{done // 1048576} из {total // 1048576} МБ' if total else f'{done // 1048576} МБ')
                if total and done != total:
                    raise OSError('Загрузка прервалась.')
            if digest:
                with part.open('rb') as file:
                    if hashlib.file_digest(file, 'sha256').hexdigest() != digest:
                        part.unlink()
                        raise OSError('Контрольная сумма загрузки не совпала.')
            part.replace(path)
            return
        except OSError as error:
            if isinstance(error,HTTPError) and error.code == 416:
                part.unlink(missing_ok=True)
            if attempt == 2:
                raise


def prepare(destination, report):
    destination = Path(destination)
    if complete_model(destination):
        return
    destination.mkdir(parents=True,exist_ok=True)
    file = destination/'model.bin'
    if file.exists():
        raise ValueError(f'В папке {destination} уже есть другая или повреждённая модель. Укажите пустую папку.')
    if shutil.disk_usage(destination).free < MODEL_BYTES + 32*1024**2:
        raise OSError('Для установки модели нужно около 1,7 ГБ свободного места.')
    for name in MODEL_FILES:
        download(SOURCE+name, destination/name, lambda message: report('Загрузка Whisper · '+message),
                 MODEL_SHA256 if name=='model.bin' else None, MODEL_BYTES if name=='model.bin' else None)
    if not complete_model(destination):
        raise OSError('Проверка установленной модели не прошла.')

def setup_window(destination):
    import tkinter as tk
    from tkinter import messagebox, ttk
    from queue import Empty, Queue
    from threading import Thread
    window = tk.Tk()
    window.title('Локальная расшифровка — первый запуск')
    window.geometry('545x190')
    status = ttk.Label(window,text='Для первого запуска нужна модель Whisper (1,62 ГБ).')
    status.pack(pady=(22,10))
    ttk.Label(window,text='После скачивания программа работает без интернета.').pack()
    events = Queue()
    result = False
    def worker():
        try:
            prepare(destination,lambda value: events.put(('progress',value)))
            events.put(('done',None))
        except Exception as error:
            events.put(('error',str(error)))
    def poll():
        nonlocal result
        try:
            while True:
                event,value = events.get_nowait()
                if event == 'done':
                    result = True
                    window.destroy()
                    return
                if event == 'error':
                    messagebox.showerror('Модель не установлена',value+'\n\nПовторный запуск продолжит загрузку.',parent=window)
                    button.configure(state='normal')
                else:
                    status.configure(text=value)
        except Empty:
            window.after(150,poll)
    def start():
        button.configure(state='disabled')
        status.configure(text='Подключаюсь к серверу моделей…')
        Thread(target=worker,daemon=True).start()
    button = ttk.Button(window,text='Скачать и открыть приложение',command=start)
    button.pack(pady=14)
    ttk.Button(window,text='Закрыть',command=window.destroy).pack()
    window.after(150,poll)
    window.mainloop()
    return result
