"""Build the portable Windows x64 executable with the locked Python environment."""
import argparse
import hashlib
import os
from pathlib import Path
import struct
import sys
import zipfile
import PyInstaller.__main__

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'dist')
    args = parser.parse_args()
    if sys.platform != 'win32' or struct.calcsize('P') != 8:
        parser.error('Build using 64-bit Python on Windows.')
    output = args.output.resolve()
    build = ROOT/'build'
    build.mkdir(exist_ok=True)
    os.chdir(ROOT)
    common = ['--windowed','--noconfirm','--name','LocalTranscriber','--icon',str(ROOT/'app.ico')]
    PyInstaller.__main__.run(common + [
        '--onedir','--distpath',str(build/'engine'),'--workpath',str(build/'engine-cache'),
        '--specpath',str(build/'engine-spec'),
        '--add-data',str(ROOT/'index.html')+';.',
        '--collect-data','faster_whisper','--collect-binaries','ctranslate2',
        '--collect-binaries','av','--collect-binaries','onnxruntime',
        '--copy-metadata','huggingface_hub','--copy-metadata','tqdm',
        '--exclude-module','torch','--exclude-module','transformers',
        '--exclude-module','tensorflow','--exclude-module','scipy',
        '--exclude-module','pandas','--exclude-module','matplotlib',
        '--exclude-module','IPython','--exclude-module','pytest',
        '--exclude-module','onnxruntime.quantization','--exclude-module','onnxruntime.tools',
        str(ROOT/'launcher.py')])
    engine = build/'engine'/'LocalTranscriber'
    archive = build/'engine.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as bundle:
        for path in sorted(engine.rglob('*')):
            if path.is_file():
                bundle.write(path,path.relative_to(engine))
    with archive.open('rb') as file:
        fingerprint = hashlib.file_digest(file,'sha256').hexdigest()
    engine_id = build/'engine-id.txt'
    engine_id.write_text(fingerprint,encoding='ascii')
    PyInstaller.__main__.run(common + [
        '--onefile','--distpath',str(output),'--workpath',str(build/'bootstrap-cache'),
        '--specpath',str(build/'bootstrap-spec'),'--add-data',str(archive)+';.',
        '--add-data',str(engine_id)+';.',
        str(ROOT/'one_click.py')])

if __name__ == '__main__':
    main()
