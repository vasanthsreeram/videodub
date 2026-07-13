# Vas Voice Studio

FastAPI + custom HTML voice tool for Vas.

## Stack

- Backend: FastAPI / Uvicorn
- Frontend: custom HTML/CSS/JS with CDN Tailwind + Alpine
- Port: `6386`
- Host target: `hcserver` at `/Users/hcserver/Projects/videodub`
- TTS / voice generation: **Higgs Audio v3 via MLX only**
- Model: `bosonai/higgs-audio-v3-tts-4b`
- Active Vas reference on hcserver: `/Users/hcserver/Projects/mlx-audio-higgs-test/vas_reference_new.wav`

Gradio is no longer the live stack.

## Run

```bash
cd /Users/hcserver/Projects/videodub
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m uvicorn app.fastapi_app:app --host 0.0.0.0 --port 6386
```

Open `http://localhost:6386` or `dub.lintware.com` when the proxy points to hcserver:6386.

## Tabs

### Speech Studio

- Script editor
- Higgs v3 tag editor
- Presets:
  - `A anchor neutral t0.55` — current best identity anchor
  - `V8 full preset` — comparison only
  - `Identity mild t0.8`
- A/B/C candidate generation
- Generated outputs saved under `runs/speech-studio/<jobid>/`

### Dubbing

- Upload audio/video
- Prepare job / extract audio
- ASR mode selector is currently manual/placeholder-oriented
- Edit target transcript/script
- Generate dubbed output with **Higgs only**

Do not use Qwen TTS for Vas voice deliverables.

### Song Dub

Planning/workspace layer for timed song dubbing:

- Upload source song/audio
- Source/target language
- Lyrics/notes
- Phrase timing CSV
- Workflow level: Fast proof / Better musicality / Proper song dub
- Creates `runs/song-dub/<jobid>/` with source file, `phrase_timing.csv`, `song_dub_plan.md`, metadata

Actual stem separation/SVC/mixdown backend is still future work.

## Vas voice rules

- Use canonical Vas profile/reference only.
- Current anchor: neutral/no prefix, temperature `0.55`.
- V8 used `<|emotion:elation|><|prosody:expressive_high|><|prosody:speed_fast|>`, but do not assume that generalizes.
- Avoid pitch/formant/speed manipulation for Vas voice.
