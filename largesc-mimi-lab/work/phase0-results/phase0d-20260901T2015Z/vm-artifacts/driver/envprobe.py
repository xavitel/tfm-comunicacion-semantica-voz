import json, platform, sys, os, hashlib
if len(sys.argv) > 1:
    sys.path.append(sys.argv[1])  # ANEXADO al final: no sombrea numpy/huggingface_hub del venv
info = {"python": sys.version.split()[0], "executable": sys.executable, "platform": platform.platform(), "sys_path_appended": sys.argv[1] if len(sys.argv) > 1 else None}
for m in ("torch","torchaudio","moshi","huggingface_hub","numpy","soundfile","speechbrain","pytest","safetensors","sentencepiece","faster_whisper","ctranslate2"):
    try:
        mod = __import__(m); info[m] = {"version": getattr(mod, "__version__", "?"), "location": os.path.dirname(getattr(mod, "__file__", "") or "")}
    except Exception as e:
        info[m] = {"version": None, "error": type(e).__name__}
try:
    import torch
    info["cuda"] = {"version": torch.version.cuda, "available": torch.cuda.is_available(), "cudnn": torch.backends.cudnn.version()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0); info["gpu"] = {"name": p.name, "vram_bytes": p.total_memory, "capability": f"{p.major}.{p.minor}"}
except Exception as e:
    info["cuda"] = {"error": repr(e)}
try:
    from moshi.models import loaders
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(loaders.DEFAULT_REPO, loaders.MIMI_NAME, local_files_only=True)
    rp = os.path.realpath(p); h = hashlib.sha256()
    with open(rp, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    info["mimi_checkpoint"] = {"repo": loaders.DEFAULT_REPO, "filename": loaders.MIMI_NAME, "size_bytes": os.path.getsize(rp), "sha256": h.hexdigest(), "resolved_via": "hf_hub_download(local_files_only=True)", "cache_root": "/root/.cache/huggingface/hub"}
except Exception as e:
    info["mimi_checkpoint"] = {"error": repr(e)}
info["env_offline"] = {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
print(json.dumps(info, indent=2))
