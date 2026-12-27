"""Single speech model and optional existing local Ollama installation."""
import os
from pathlib import Path
import sys

MODEL_NAME = 'whisper-large-v3-turbo'
MODEL_FILES = ('config.json','preprocessor_config.json','tokenizer.json','vocabulary.json','model.bin')
MODEL_BYTES = 1617884929
MODEL_REVISION = '0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf'
MODEL_SHA256 = 'e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da'

def application_directory():
    return Path(os.environ.get('LOCALAPPDATA',Path.home()))/'LocalTranscriber' if getattr(sys,'frozen',False) else Path(__file__).resolve().parent

def complete_model(path):
    return all((path/name).is_file() for name in MODEL_FILES) and (path/'model.bin').stat().st_size == MODEL_BYTES

def whisper_directory(root):
    override = os.environ.get('TRANSCRIBER_WHISPER')
    if override:
        return Path(override).expanduser().resolve()
    sibling = Path(sys.executable).parent/'models'/MODEL_NAME
    standard = root/'models'/MODEL_NAME
    if complete_model(standard):
        return standard
    if getattr(sys,'frozen',False) and complete_model(sibling):
        return sibling
    cache = Path.home()/'.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots'/MODEL_REVISION
    return cache if complete_model(cache) else standard

def ollama_candidates():
    configured = os.environ.get('TRANSCRIBER_RUNTIME','')
    roots = [Path(configured)] if configured else []
    roots.extend([Path.home()/'.local-transcriber/runtime', *Path.home().glob('Documents/ChatGPT/*/.runtime')])
    for root in roots:
        yield root/'ollama/ollama.exe',root/'ollama-models'
    yield Path(os.environ.get('LOCALAPPDATA',''))/'Programs/Ollama/ollama.exe',Path(os.environ.get('OLLAMA_MODELS') or Path.home()/'.ollama/models')
