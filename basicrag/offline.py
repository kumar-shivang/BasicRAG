"""Local-only model provisioning and lifecycle. Single CLI session per host/user."""
import contextlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request

MODEL = 'lfm3:1.7b'
VISION_MODEL = 'lfm3-vl:2b'
OLLAMA_MODELS = (MODEL, VISION_MODEL)
BASE_URL = 'http://127.0.0.1:11434'
# d1 uses repository-supplied code. Pin an explicit revision; review it before use.
ARTIFACTS = {
    'decision': ('LiquidAI/d1-2B', 'cfe5760ff5d5998f91d9ac56bd4b2dbd96996d41'),
    'embedding': ('Qwen/Qwen3-Embedding-0.6B', None),
    'reranker': ('BAAI/bge-reranker-v2-m3', None),
}

def offline_env():
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
        LANGSMITH_TRACING='false', LANGCHAIN_TRACING_V2='false', DO_NOT_TRACK='1',
        NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost')

def ollama(path, payload=None):
    # Fixed loopback endpoint, no proxies or automatic cloud fallback.
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(BASE_URL+path, data=data, headers={'Content-Type':'application/json'})
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=180) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f'Ollama HTTP {exc.code}: {exc.read().decode(errors="replace")}') from exc

def installed_model(model=MODEL):
    return any(model in (m.get('name'), m.get('model')) for m in ollama('/api/tags')['models'])

def resident_model(model):
    return any(model in (m.get('name'), m.get('model')) for m in ollama('/api/ps')['models'])

def unload_model(model):
    ollama('/api/generate', {'model':model,'keep_alive':0,'stream':False})

def register_ollama(manager):
    for model in OLLAMA_MODELS:
        manager.register(model, lambda m=model: unload_model(m), lambda m=model: resident_model(m))

def unload_llm():
    unload_model(MODEL)

@contextlib.contextmanager
def session_lock():
    import fcntl
    directory = Path.home()/'.cache'/'basicrag'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'gpu.lock').open('a') as f:
        try: fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('Another BasicRag session is running') from None
        yield

@contextlib.contextmanager
def generation_session(manager=None):
    if not installed_model(): raise RuntimeError(f'Missing local Ollama model {MODEL}; provision first')
    from langchain_ollama import ChatOllama
    # Keep the generation budget available for tool calls and the visible answer.
    model=ChatOllama(model=MODEL, base_url=BASE_URL, temperature=0, num_ctx=16384,
                     num_predict=1024, reasoning=False, keep_alive='120s', client_kwargs={'trust_env':False})
    if manager is not None:
        from .residency import ManagedChat
        model = ManagedChat(model, manager, MODEL)
    try: yield model
    finally:
        try: unload_llm()
        except Exception as exc:
            print(f"Warning: LFM unload failed; idle timeout remains active: {exc}",file=sys.stderr)


def prepare(root: Path):
    """Explicit online-only action, no downloads during index or ask."""
    from huggingface_hub import snapshot_download, HfApi
    root.mkdir(parents=True,exist_ok=True)
    manifest={}
    old_manifest = root/'manifest.json'
    if (root/'decision').exists() and (not old_manifest.exists() or json.loads(old_manifest.read_text()).get('decision',{}).get('repo') != ARTIFACTS['decision'][0]):
        raise ValueError('Old or incomplete decision artifacts: choose a fresh --models directory')
    for name,(repo,revision) in ARTIFACTS.items():
        revision = revision or HfApi().model_info(repo).sha
        snapshot_download(repo_id=repo, revision=revision, local_dir=root/name)
        manifest[name]={'repo':repo,'revision':revision}
    subprocess.run(['docling-tools','models','download','--output-dir',str(root/'docling')],check=True)
    for model in OLLAMA_MODELS:
        subprocess.run(['ollama','pull',model],check=True,env={**os.environ,'OLLAMA_HOST':BASE_URL})
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))


def doctor(root: Path):
    """Static checks, not a model inference test."""
    import importlib.util
    problems=[]
    for name in (*ARTIFACTS,'docling'):
        p=root/name
        if not p.is_dir() or not any(p.iterdir()): problems.append(f'Missing artifacts: {p}')
    if not (root/'manifest.json').is_file(): problems.append('Missing model manifest; run prepare or copy provisioned artifacts')
    for mod in ('langgraph','langchain_ollama','sentence_transformers','transformers','torch','docling','duckdb','pytesseract','pymupdf'):
        if importlib.util.find_spec(mod) is None: problems.append(f'Missing Python dependency: {mod}')
    if not shutil.which('tesseract'): problems.append('Missing Tesseract executable')
    try:
        for model in OLLAMA_MODELS:
            if not installed_model(model): problems.append(f'Missing Ollama model: {model}')
    except Exception as exc: problems.append(f'Local Ollama unavailable: {exc}')
    if (root/'manifest.json').is_file():
        try:
            manifest = json.loads((root/'manifest.json').read_text())
            if manifest.get('decision',{}).get('repo') != ARTIFACTS['decision'][0]: problems.append('Old decision artifacts: run prepare with a new models directory')
        except (ValueError, OSError) as exc: problems.append(f'Invalid manifest: {exc}')
    return problems


def embedding_identity(root):
    manifest=json.loads((root/'manifest.json').read_text())
    entry=manifest['embedding']
    return f"local:{entry['repo']}@{entry['revision']}:query-prompt-v1"
