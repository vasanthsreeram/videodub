#!/bin/bash
set -e

source /opt/conda/etc/profile.d/conda.sh
conda activate qwen-dub

echo "======================================"
echo "Vas Voice Dubber - Starting..."
echo "======================================"
echo "Mode: audio-only dubbing"
echo "Environment: qwen-dub (Python 3.12)"
echo "Work directory: ${DUB_WORKDIR}"
echo "Voice reference: ${VAS_VOICE_REFERENCE:-assets/vas_reference.wav}"
echo "HuggingFace cache: ${HF_HOME}"
echo "======================================"

if [ -z "${DEEPSEEK_API_KEY}" ]; then
    echo "WARNING: DEEPSEEK_API_KEY not set. Translation will fail."
fi

cd /app/videodub
exec python app/gradio_app.py "$@"
