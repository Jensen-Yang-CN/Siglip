"""Download openai CLIP and google SigLIP locally from ModelScope (HF mirror).

Direct huggingface.co access is blocked on this machine; ModelScope mirrors the
repos. We use allow_patterns to fetch ONLY what transformers needs so we don't
pull the redundant pytorch/tf/flax weight copies (each ~1.7GB).
"""
import os
import time
from modelscope import snapshot_download

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE, "models")

# (modelscope model_id, local folder name, allow patterns)
TARGETS = [
    (
        "AI-ModelScope/clip-vit-large-patch14",
        "clip-vit-large-patch14",
        [
            "config.json",
            "preprocessor_config.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "special_tokens_map.json",
            "model.safetensors",
        ],
    ),
    (
        "google/siglip-base-patch16-224",
        "siglip-base-patch16-224",
        [
            "config.json",
            "preprocessor_config.json",
            "tokenizer_config.json",
            "tokenizer.model",
            "spiece.model",
            "sentencepiece.bpe.model",
            "model.safetensors",
        ],
    ),
]

for model_id, folder, patterns in TARGETS:
    local_dir = os.path.join(MODELS_DIR, folder)
    os.makedirs(MODELS_DIR, exist_ok=True)
    print(f"[{time.strftime('%H:%M:%S')}] Downloading {model_id} -> {local_dir}", flush=True)
    try:
        snapshot_download(
            model_id,
            revision="master",
            local_dir=local_dir,
            allow_patterns=patterns,
            max_workers=4,
        )
        print(f"[{time.strftime('%H:%M:%S')}] DONE {model_id}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[{time.strftime('%H:%M:%S')}] FAIL {model_id}: {e}", flush=True)

print(f"[{time.strftime('%H:%M:%S')}] all finished", flush=True)
