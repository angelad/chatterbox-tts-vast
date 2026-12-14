
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/workspace/hf_cache \
    SERVERLESS=true \
    MODEL_PORT=8000 \
    WORKER_PORT=3000 \
    USE_SSL=false \
    REPORT_ADDR=https://run.vast.ai \
    MODEL_LOG_FILE=/opt/workspace/model.log

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    libsndfile1 \
    sox \
    libsox-fmt-all \
    ffmpeg \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cu128 \
    torchaudio==2.7.1

RUN pip install --no-cache-dir \
    "numpy>=1.26.0,<2.0" \
    "librosa>=0.10.2" \
    soundfile \
    safetensors \
    omegaconf \
    einops \
    diffusers \
    conformer \
    s3tokenizer \
    transformers \
    huggingface-hub \
    pyloudnorm \
    pyyaml \
    fastapi \
    uvicorn \
    vastai \
    pydantic

RUN pip install --no-cache-dir pykakasi spacy-pkuseg russian-text-stresser dicta-onnx || true
RUN pip install --no-cache-dir resemble-perth || pip install --no-cache-dir "git+https://github.com/resemble-ai/Perth.git@master"
RUN pip install --no-cache-dir --no-deps chatterbox-tts
RUN python -c "import torch, torchaudio; from chatterbox.mtl_tts import ChatterboxMultilingualTTS; print('Chatterbox OK', torch.__version__, torch.version.cuda)"

ARG PRELOAD_MODEL=0
RUN mkdir -p /opt/vast-tts /opt/workspace/hf_cache && \
    if [ "$PRELOAD_MODEL" = "1" ]; then \
        python -c "from chatterbox.mtl_tts import ChatterboxMultilingualTTS; ChatterboxMultilingualTTS.from_pretrained(device='cpu')"; \
    fi

WORKDIR /opt/vast-tts
COPY tts_server.py worker.py start.sh /opt/vast-tts/
COPY refs /opt/vast-tts/refs
RUN sed -i 's/\r$//' /opt/vast-tts/start.sh && chmod +x /opt/vast-tts/start.sh

EXPOSE 3000 8000
CMD ["/bin/bash", "/opt/vast-tts/start.sh"]
