# DynamicsPLM fine-tuning: two Python environments in one public image, as in the built-in tool.
#   system python 3.10  : the trainer and the SDK (torch 1.13.1, pytorch-lightning 1.8.4, transformers 4.28.0), the pins of
#                         the upstream environment.sh that the built-in image installs
#   /opt/bioemu-env     : BioEmu 1.3.1 (torch 2.6, jax 0.4.35, tensorflow-cpu 2.16.2), which cannot share an environment with it
FROM python:3.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates build-essential libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Trainer environment. One pip call so the resolver sees the torch pin together with everything else (a split install let a
# transitive dependency upgrade torch). The unpinned packages of the upstream environment.sh are pinned here to the versions
# the local CPU smoke test ran with. The SDK comes from a pinned commit of the public repo (PyPI 0.7.1 lacks tm.log_dataset).
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu116 \
    https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz \
    torch==1.13.1+cu116 torchvision==0.14.1+cu116 "numpy<2" "setuptools<70" \
    pytorch-lightning==1.8.4 transformers==4.28.0 "peft==0.3.0" "accelerate==0.20.3" \
    "torchmetrics==0.9.3" easydict==1.15 biopython==1.88 scipy==1.15.3 lmdb==3.0.0 pandas==2.3.3 \
    fair-esm==2.0.0 biotite==1.2.0 huggingface-hub==0.36.2 pyyaml tqdm requests

# BioEmu environment (BioEmu is MIT). torch is pinned to the cu124 build: an unpinned resolve picks a newer CUDA build whose
# runtime check fails on the platform's driver and silently falls back to the CPU. bioemu 1.3.1 pins jax 0.4.35 but leaves
# dm-haiku open, and haiku 0.0.14+ needs a newer jax, so haiku is pinned to the last release that supports 0.4.35.
# tensorflow-cpu newer than 2.16.2 double-registers xla protos against the python protobuf and aborts on import.
RUN python -m venv /opt/bioemu-env \
    && /opt/bioemu-env/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/bioemu-env/bin/pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu124 \
       "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" "torchaudio==2.6.0+cu124" "bioemu[cuda]==1.3.1" "dm-haiku==0.0.13" \
    && /opt/bioemu-env/bin/pip install --no-cache-dir "tensorflow-cpu==2.16.2"

# Foldseek release 10-941cd33 (GPL-3.0, used as a separate program to compute 3Di tokens), checksum checked. It was the
# latest release from 2025-01 until 2026-12-01, i.e. what the built-in image downloaded.
RUN curl -fsSL -o /tmp/foldseek.tar.gz https://github.com/steineggerlab/foldseek/releases/download/10-941cd33/foldseek-linux-avx2.tar.gz \
    && echo "e6a3e3860e76b0b7b858736f627fe680d4d7f0fc7298301d8a92b9f711d74ac7  /tmp/foldseek.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/foldseek.tar.gz -C /opt && rm /tmp/foldseek.tar.gz && test -x /opt/foldseek/bin/foldseek
ENV FOLDSEEK_BIN=/opt/foldseek/bin/foldseek

# Weights, baked at build (the runtime has no network) OUTSIDE /app.
# 1. SaProt-650M (MIT) as a plain directory at a pinned revision; DynamicsPLM opens vocab.txt in it as a file.
ENV DPLM_BASE_DIR=/opt/dynamicsplm/SaProt_650M_AF2
RUN python -c "from huggingface_hub import snapshot_download as d; \
d(repo_id='westlake-repl/SaProt_650M_AF2', revision='d9b9ad00ef61c0990e611b2b43f2231c7de24b38', local_dir='/opt/dynamicsplm/SaProt_650M_AF2', \
local_dir_use_symlinks=False, allow_patterns=['config.json','pytorch_model.bin','vocab.txt','tokenizer_config.json','special_tokens_map.json'])" \
    && echo "513c39088804b74309d961174d5fc7aeabfb9b79d2814cdc7e465d4fe4b9f216  /opt/dynamicsplm/SaProt_650M_AF2/pytorch_model.bin" | sha256sum -c - \
    && rm -rf /opt/dynamicsplm/SaProt_650M_AF2/.cache /opt/dynamicsplm/SaProt_650M_AF2/.huggingface
# 2. BioEmu checkpoint bioemu-v1.1 (the default model; MIT) into the HF cache, with refs/main pointing at the pinned revision so
#    that an offline lookup by repo id (no revision) finds it.
ENV HF_HOME=/opt/hf
RUN /opt/bioemu-env/bin/python -c "from huggingface_hub import snapshot_download as d; \
d(repo_id='microsoft/bioemu', revision='1fec9d4473a9da04f5e60026a70d7a93fb893e9e', allow_patterns=['checkpoints/bioemu-v1.1/*'])" \
    && mkdir -p /opt/hf/hub/models--microsoft--bioemu/refs \
    && printf '%s' 1fec9d4473a9da04f5e60026a70d7a93fb893e9e > /opt/hf/hub/models--microsoft--bioemu/refs/main
# 3. AlphaFold2 parameters (CC BY 4.0), where BioEmu looks for them: $HOME/.cache/colabfold/params, with HOME=/opt/bioemu-home
#    for the BioEmu subprocess (dplm_data.py). The marker file is what BioEmu checks before it would download.
ENV BIOEMU_HOME=/opt/bioemu-home
RUN mkdir -p /opt/bioemu-home/.cache/colabfold/params \
    && curl -fsSL -o /tmp/af2_params.tar https://storage.googleapis.com/alphafold/alphafold_params_2021-07-14.tar \
    && tar -xf /tmp/af2_params.tar -C /opt/bioemu-home/.cache/colabfold/params \
    && touch /opt/bioemu-home/.cache/colabfold/params/download_finished.txt && rm /tmp/af2_params.tar
# 4. BioEmu's SO3 lookup tables are sequence independent; computing them once here saves minutes per sample.
ENV BIOEMU_SO3_DIR=/opt/bioemu_cache/so3
RUN mkdir -p /opt/bioemu_cache/so3 && /opt/bioemu-env/bin/python -c "from huggingface_hub import snapshot_download; \
from bioemu.model_utils import load_sdes; snap = snapshot_download(repo_id='microsoft/bioemu', revision='1fec9d4473a9da04f5e60026a70d7a93fb893e9e', \
allow_patterns=['checkpoints/bioemu-v1.1/*']); \
load_sdes(model_config_path=snap + '/checkpoints/bioemu-v1.1/config.yaml', cache_so3_dir='/opt/bioemu_cache/so3')"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

WORKDIR /app
COPY . /app
