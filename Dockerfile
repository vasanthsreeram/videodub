# Audio-only Vas Voice Dubbing Pipeline
# Qwen ASR/TTS + DeepSeek translation + Gradio UI.
# GPU strongly recommended for Qwen TTS; CPU can be attempted with ALLOW_CPU_TTS=1.

FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    wget \
    curl \
    ffmpeg \
    sox \
    libsndfile1 \
    build-essential \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ENV CONDA_ROOT=/opt/conda
RUN wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/miniforge.sh && \
    bash /tmp/miniforge.sh -b -p ${CONDA_ROOT} && \
    rm /tmp/miniforge.sh && \
    ${CONDA_ROOT}/bin/conda clean -afy

ENV PATH=${CONDA_ROOT}/bin:$PATH
RUN conda create -y -n qwen-dub python=3.12 && conda clean -afy

SHELL ["/bin/bash", "-c"]

RUN /opt/conda/bin/conda run -n qwen-dub pip install --no-cache-dir \
    torch==2.4.0 torchaudio==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121

RUN /opt/conda/bin/conda run -n qwen-dub pip install --no-cache-dir \
    'gradio>=5.24.0' \
    'openai>=1.0.0' \
    soundfile \
    numpy \
    python-dotenv \
    transformers==4.57.6 \
    accelerate==1.12.0 \
    einops \
    librosa \
    sox \
    nagisa==0.2.11 \
    soynlp==0.0.493 \
    qwen-omni-utils \
    flask \
    pytz \
    onnxruntime

RUN /opt/conda/bin/conda run -n qwen-dub pip install --no-cache-dir --no-deps qwen-asr qwen-tts
RUN /opt/conda/bin/conda run -n qwen-dub pip install --no-cache-dir flash-attn --no-build-isolation || echo "flash-attn optional"

WORKDIR /app/videodub
COPY app/ ./app/
COPY assets/ ./assets/
COPY requirements.txt ./
COPY scripts/ ./scripts/
COPY README.md ./

RUN mkdir -p /app/runs /app/cache

ENV DUB_WORKDIR=/app/runs
ENV VAS_VOICE_REFERENCE=/app/videodub/assets/vas_reference.wav
ENV HF_HOME=/app/cache/huggingface
ENV TRANSFORMERS_CACHE=/app/cache/huggingface
ENV TORCH_HOME=/app/cache/torch
ENV QWEN_TTS_X_VECTOR_ONLY=1

EXPOSE 7860

COPY scripts/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["--host", "0.0.0.0", "--port", "7860"]
