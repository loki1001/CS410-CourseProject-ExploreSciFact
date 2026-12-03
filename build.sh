#!/usr/bin/env bash
set -e

export HF_HUB_CACHE="$PWD/data/scifact/model_cache"
export HF_HUB_VERBOSITY=info
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-render.txt
python download_data.py

python -u - <<'PY'
from huggingface_hub import hf_hub_download
from semantic_retrieval import SEMANTIC_MODEL_NAME

model_files = [
    "modules.json",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
    "config.json",
    "model.safetensors",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "vocab.txt",
    "1_Pooling/config.json",
]

for filename in model_files:
    print(f"Downloading semantic model file: {filename}")
    hf_hub_download(SEMANTIC_MODEL_NAME, filename, etag_timeout=30)
PY

HF_HUB_OFFLINE=1 python -u - <<'PY'
from dataset import load_corpus
from semantic_retrieval import SemanticDocumentIndex

print("Preparing the SciFact semantic index.")
documents_by_id = load_corpus()
SemanticDocumentIndex(documents_by_id)
print("Semantic index ready.")
PY
