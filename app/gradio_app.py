from __future__ import annotations

import argparse
import csv
import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

from pipeline import LANGUAGE_CHOICES, run_pipeline
from higgs_studio import (
    DEFAULT_SCRIPT,
    EMOTIONS,
    LOCAL_VAS_PROFILE,
    LOCAL_VAS_REFERENCE,
    V8_PREFIX,
    V8_REFERENCE_WAV,
    GenerationConfig,
    generate_candidates,
    get_preset,
    get_reference_text,
    get_v8_reference_path,
)

load_dotenv()


def run_ui(media_file, target_language, source_language):
    if media_file is None:
        raise gr.Error("Upload an audio file first.")

    logs: list[str] = []

    def log(msg: str):
        logs.append(str(msg))

    path = media_file if isinstance(media_file, str) else getattr(media_file, "name", media_file)
    meta = run_pipeline(str(path), target_language, source_language, progress_log=log)
    summary = (
        f"✅ Dub complete\n"
        f"Detected source: {meta.get('detected_language')}\n"
        f"Target voice: Vas reference clone\n"
        f"Target language: {meta.get('target_language')}\n"
        f"Elapsed: {meta.get('elapsed_s', 0):.1f}s\n"
    )
    if meta.get("tts_warning"):
        summary += f"\nTiming note: {meta['tts_warning']}\n"
    details = (
        f"Transcript:\n{meta.get('transcript','')}\n\n"
        f"Translation:\n{meta.get('translated_text','')}\n\n"
        f"Job dir: {meta.get('job_dir')}\n"
        f"Voice reference: {meta.get('voice_reference')}"
    )
    return meta["output_audio"], summary, details, "\n".join(logs)


# --- Speech Studio functions ---

def update_prefix_preview(emotion, expressive_high, speed_fast, freeform_tokens):
    """Generate live preview of the prefix tokens."""
    parts = []
    if emotion and emotion != "none":
        parts.append(f"<|emotion:{emotion}|>")
    if expressive_high:
        parts.append("<|prosody:expressive_high|>")
    if speed_fast:
        parts.append("<|prosody:speed_fast|>")
    if freeform_tokens and freeform_tokens.strip():
        parts.append(freeform_tokens.strip())
    return "".join(parts) if parts else "(no prefix)"


def update_full_text_preview(script, emotion, expressive_high, speed_fast, freeform_tokens):
    """Generate live preview of full text with prefix."""
    prefix = update_prefix_preview(emotion, expressive_high, speed_fast, freeform_tokens)
    if prefix == "(no prefix)":
        return script
    return prefix + script


def apply_preset(preset_name):
    """Apply a preset and return updated control values."""
    if preset_name == "A anchor neutral t0.55":
        return "none", False, False, "", 0.55
    elif preset_name == "V8 full preset":
        return "elation", True, True, "", 0.55
    elif preset_name == "identity mild t0.8":
        return "none", False, False, "", 0.8
    else:  # custom
        return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()


def run_speech_studio(
    script,
    preset,
    emotion,
    expressive_high,
    speed_fast,
    freeform_tokens,
    temperature,
    max_new_tokens,
    candidate_count,
    progress=gr.Progress()
):
    """Run TTS generation on hcserver and return candidates."""
    if not script or not script.strip():
        raise gr.Error("Please enter a script to generate.")

    logs: list[str] = []

    def log(msg: str):
        logs.append(str(msg))
        # Update progress with message
        progress(0, desc=msg)

    # Build config from UI values
    config = GenerationConfig(
        script=script.strip(),
        temperature=temperature,
        max_new_tokens=int(max_new_tokens),
        emotion=emotion if emotion else "none",
        expressive_high=expressive_high,
        speed_fast=speed_fast,
        freeform_tokens=freeform_tokens if freeform_tokens else ""
    )

    # Map preset dropdown to internal name
    preset_map = {
        "A anchor neutral t0.55": "a_anchor",
        "V8 full preset": "v8_full",
        "identity mild t0.8": "identity_mild",
        "custom": "custom"
    }
    preset_key = preset_map.get(preset, "custom")

    log(f"Starting generation with {candidate_count} candidate(s)...")
    log(f"Preset: {preset_key}, Temp: {temperature}, Emotion: {emotion}")

    try:
        job_dir, results, summary = generate_candidates(
            config=config,
            candidate_count=int(candidate_count),
            preset=preset_key,
            log=log
        )

        # Prepare outputs
        audio_a = None
        audio_b = None
        audio_c = None

        for r in results:
            wav_path = str(r.local_wav) if r.local_wav and r.local_wav.exists() else None
            mp3_path = str(r.local_mp3) if r.local_mp3 and r.local_mp3.exists() else None
            audio_path = mp3_path or wav_path

            if r.candidate_id == "A":
                audio_a = audio_path
            elif r.candidate_id == "B":
                audio_b = audio_path
            elif r.candidate_id == "C":
                audio_c = audio_path

        return audio_a, audio_b, audio_c, summary, "\n".join(logs)

    except Exception as e:
        logs.append(f"ERROR: {e}")
        return None, None, None, f"Generation failed: {e}", "\n".join(logs)


# --- Theme and CSS ---

THEME = gr.themes.Soft(
    primary_hue="stone",
    secondary_hue="gray",
    neutral_hue="stone",
    radius_size="lg",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
)

CSS = """
:root {
  --panel: #ffffff;
  --soft: #f5f5f4;
  --line: #e7e5e4;
  --text: #1c1917;
  --muted: #78716c;
  --accent: #57534e;
}
.gradio-container {
  max-width: 1200px !important;
  margin: auto !important;
  background: linear-gradient(180deg, #fafafa 0%, #f3f4f6 100%) !important;
  color: var(--text) !important;
}
#hero {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 22px;
  padding: 28px;
  box-shadow: 0 18px 45px rgba(15, 23, 42, 0.06);
}
#hero h1 { margin: 0 0 8px 0; font-size: 2.2rem; letter-spacing: -0.04em; }
#hero p { color: var(--muted); margin: 0; font-size: 1.02rem; }
.card {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 18px;
  padding: 18px;
}
.primary-btn button {
  border-radius: 14px !important;
  min-height: 46px !important;
  font-weight: 700 !important;
}
textarea, input, select { border-radius: 12px !important; }

/* Speech Studio specific styles */
.studio-header {
  background: linear-gradient(135deg, #f8f8f8 0%, #e8e8e8 100%);
  border: 1px solid var(--line);
  border-radius: 18px;
  padding: 20px 24px;
  margin-bottom: 16px;
}
.studio-header h2 { margin: 0 0 4px 0; font-size: 1.5rem; color: var(--text); }
.studio-header p { margin: 0; color: var(--muted); font-size: 0.95rem; }
.warning-box {
  background: #fef3c7;
  border: 1px solid #f59e0b;
  border-radius: 12px;
  padding: 12px 16px;
  color: #92400e;
  font-size: 0.9rem;
}
.info-box {
  background: #f0f9ff;
  border: 1px solid #0ea5e9;
  border-radius: 12px;
  padding: 12px 16px;
  color: #0369a1;
  font-size: 0.9rem;
}
.profile-info {
  background: var(--soft);
  border-radius: 12px;
  padding: 14px;
  font-family: monospace;
  font-size: 0.85rem;
  color: var(--muted);
}
.preview-box {
  background: #f9fafb;
  border: 1px dashed var(--line);
  border-radius: 10px;
  padding: 12px;
  font-family: monospace;
  font-size: 0.85rem;
  white-space: pre-wrap;
  word-break: break-word;
}
.caution-box {
  background: #fef2f2;
  border: 1px solid #ef4444;
  border-radius: 12px;
  padding: 12px 16px;
  color: #991b1b;
  font-size: 0.9rem;
}

/* Mobile responsive styles */
@media (max-width: 768px) {
  .gradio-container {
    padding: 8px !important;
  }
  #hero {
    padding: 16px;
    border-radius: 14px;
  }
  #hero h1 {
    font-size: 1.5rem;
  }
  #hero p {
    font-size: 0.9rem;
  }
  .card {
    padding: 12px;
    border-radius: 12px;
  }
  .studio-header {
    padding: 14px 16px;
    border-radius: 12px;
  }
  .studio-header h2 {
    font-size: 1.2rem;
  }
  .studio-header p {
    font-size: 0.85rem;
  }
  .warning-box, .info-box, .caution-box {
    padding: 10px 12px;
    font-size: 0.8rem;
  }
  .profile-info {
    padding: 10px;
    font-size: 0.75rem;
    word-break: break-all;
  }
  .preview-box {
    padding: 8px;
    font-size: 0.75rem;
  }
  /* Stack rows vertically on mobile */
  .gr-row, .gradio-row {
    flex-direction: column !important;
  }
  .gr-column, .gradio-column {
    width: 100% !important;
    max-width: 100% !important;
    min-width: 100% !important;
  }
  /* Full-width buttons */
  .primary-btn button {
    width: 100% !important;
    min-height: 48px !important;
  }
  /* Audio outputs stack cleanly */
  .gr-audio, audio {
    width: 100% !important;
    max-width: 100% !important;
  }
  /* Prevent horizontal overflow */
  textarea, input, select {
    max-width: 100% !important;
    box-sizing: border-box !important;
  }
  /* Tab labels smaller on mobile */
  .tabs button {
    padding: 8px 12px !important;
    font-size: 0.85rem !important;
  }
  /* Sliders full width */
  .gr-slider {
    width: 100% !important;
  }
  /* Accordion header */
  .label-wrap {
    font-size: 0.9rem !important;
  }
}

@media (max-width: 480px) {
  #hero h1 {
    font-size: 1.3rem;
  }
  #hero p {
    font-size: 0.8rem;
  }
  .studio-header h2 {
    font-size: 1.1rem;
  }
  .card {
    padding: 10px;
  }
}
"""


def build_speech_studio_tab():
    """Build the Speech Studio tab UI."""
    with gr.Column():
        # Header
        gr.HTML("""
            <div class="studio-header">
                <h2>Speech Studio</h2>
                <p>Create and tune Vas voice profiles with Higgs/MLX on hcserver. Generate A/B/C candidates for comparison.</p>
            </div>
        """)

        # Warning about current anchor
        gr.HTML("""
            <div class="warning-box">
                <strong>Current anchor:</strong> A / neutral / temp 0.55 sounded best (identity-first).
                Note: Vas thinks <code>elation</code> may not translate well.
            </div>
        """)

        with gr.Row():
            # Left column: Script and controls
            with gr.Column(scale=6):
                with gr.Group(elem_classes=["card"]):
                    gr.Markdown("### Script")
                    script_input = gr.Textbox(
                        label="Text to speak",
                        value=DEFAULT_SCRIPT,
                        lines=5,
                        placeholder="Enter the script for Vas to speak..."
                    )

                    gr.Markdown("### Style Controls")
                    with gr.Row():
                        preset_dropdown = gr.Dropdown(
                            choices=["A anchor neutral t0.55", "V8 full preset", "identity mild t0.8", "custom"],
                            value="A anchor neutral t0.55",
                            label="Preset"
                        )

                    with gr.Row():
                        emotion_dropdown = gr.Dropdown(
                            choices=EMOTIONS,
                            value="none",
                            label="Emotion"
                        )
                        expressive_checkbox = gr.Checkbox(
                            value=False,
                            label="expressive_high"
                        )
                        speed_checkbox = gr.Checkbox(
                            value=False,
                            label="speed_fast"
                        )

                    freeform_input = gr.Textbox(
                        label="Freeform tokens (advanced)",
                        value="",
                        placeholder="e.g., <|prosody:pitch_high|>",
                        lines=1
                    )

                    with gr.Row():
                        temperature_slider = gr.Slider(
                            minimum=0.45,
                            maximum=0.95,
                            value=0.55,
                            step=0.05,
                            label="Temperature"
                        )
                        max_tokens_slider = gr.Slider(
                            minimum=512,
                            maximum=4096,
                            value=2048,
                            step=256,
                            label="Max new tokens"
                        )

                    with gr.Row():
                        candidate_slider = gr.Slider(
                            minimum=1,
                            maximum=3,
                            value=3,
                            step=1,
                            label="Candidate count (A/B/C)"
                        )

                    # Live previews
                    gr.Markdown("### Preview")
                    prefix_preview = gr.Textbox(
                        label="Generated prefix",
                        value="(no prefix)",
                        interactive=False,
                        elem_classes=["preview-box"]
                    )
                    full_text_preview = gr.Textbox(
                        label="Full text (prefix + script)",
                        value=DEFAULT_SCRIPT,
                        lines=3,
                        interactive=False,
                        elem_classes=["preview-box"]
                    )

                    generate_btn = gr.Button(
                        "Generate A/B/C Candidates",
                        variant="primary",
                        elem_classes=["primary-btn"]
                    )

            # Right column: Profile info and outputs
            with gr.Column(scale=5):
                with gr.Group(elem_classes=["card"]):
                    gr.Markdown("### Voice Profile")
                    gr.HTML(f"""
                        <div class="profile-info">
                            <strong>Local profile:</strong> {LOCAL_VAS_PROFILE}<br>
                            <strong>Local ref:</strong> {LOCAL_VAS_REFERENCE}<br>
                            <strong>Ref text:</strong> {get_reference_text()[:80]}...<br>
                            <strong>Model:</strong> bosonai/higgs-audio-v3-tts-4b<br>
                            <strong>Backend:</strong> hcserver (MLX only)
                        </div>
                    """)

                    gr.Markdown("### V8 Reference")
                    v8_path = get_v8_reference_path()
                    if v8_path:
                        gr.HTML(f"""
                            <div class="info-box">
                                <strong>V8 prefix:</strong> <code>{V8_PREFIX}</code><br>
                                <small>Compare your candidates against this known-good sample.</small>
                            </div>
                        """)
                        v8_audio = gr.Audio(
                            label="Odysseus V8 Reference",
                            value=str(v8_path) if v8_path.exists() else None,
                            type="filepath",
                            interactive=False
                        )
                    else:
                        gr.HTML("""
                            <div class="info-box">
                                V8 reference WAV not found at expected path.
                            </div>
                        """)

                with gr.Group(elem_classes=["card"]):
                    gr.Markdown("### Generated Candidates")
                    audio_a = gr.Audio(label="Candidate A", type="filepath")
                    audio_b = gr.Audio(label="Candidate B", type="filepath")
                    audio_c = gr.Audio(label="Candidate C", type="filepath")

                    summary_output = gr.Textbox(
                        label="Generation Summary",
                        lines=8,
                        interactive=False
                    )

        with gr.Accordion("Generation Logs", open=False):
            logs_output = gr.Textbox(
                label="Detailed logs",
                lines=20,
                interactive=False
            )

        # Wire up preset application
        preset_dropdown.change(
            fn=apply_preset,
            inputs=[preset_dropdown],
            outputs=[emotion_dropdown, expressive_checkbox, speed_checkbox, freeform_input, temperature_slider]
        )

        # Wire up live preview updates
        preview_inputs = [emotion_dropdown, expressive_checkbox, speed_checkbox, freeform_input]
        for inp in preview_inputs:
            inp.change(
                fn=update_prefix_preview,
                inputs=preview_inputs,
                outputs=[prefix_preview]
            )

        full_preview_inputs = [script_input, emotion_dropdown, expressive_checkbox, speed_checkbox, freeform_input]
        for inp in full_preview_inputs:
            inp.change(
                fn=update_full_text_preview,
                inputs=full_preview_inputs,
                outputs=[full_text_preview]
            )

        # Wire up generation
        generate_btn.click(
            fn=run_speech_studio,
            inputs=[
                script_input,
                preset_dropdown,
                emotion_dropdown,
                expressive_checkbox,
                speed_checkbox,
                freeform_input,
                temperature_slider,
                max_tokens_slider,
                candidate_slider
            ],
            outputs=[audio_a, audio_b, audio_c, summary_output, logs_output]
        )


def build_dubbing_tab():
    """Build the original dubbing tab UI."""
    with gr.Column():
        gr.HTML(
            """
            <section id="hero">
              <h1>Vas Voice Dubber</h1>
              <p>Upload audio, choose a target language, and get clean dubbed speech back in Vas's voice. No lipsync, no video rendering — just the audio.</p>
            </section>
            """
        )
        with gr.Row(equal_height=True):
            with gr.Column(scale=6, elem_classes=["card"]):
                media = gr.File(
                    label="Upload audio or video",
                    file_types=["audio", "video"],
                    type="filepath",
                )
                with gr.Row():
                    source = gr.Dropdown(["Auto"] + LANGUAGE_CHOICES, value="Auto", label="Source language")
                    target = gr.Dropdown(LANGUAGE_CHOICES[:10], value="Chinese", label="Dub into")
                run = gr.Button("Dub in Vas's voice", variant="primary", elem_classes=["primary-btn"])
            with gr.Column(scale=5, elem_classes=["card"]):
                output = gr.Audio(label="Dubbed output", type="filepath")
                summary = gr.Textbox(label="Status", lines=7, interactive=False)

        with gr.Accordion("Transcript, translation, and processing logs", open=False):
            details = gr.Textbox(label="Details", lines=14, interactive=False)
            logs = gr.Textbox(label="Logs", lines=18, interactive=False)

        gr.Markdown(
            "Tip: the app uses the fixed Vas reference clip configured by `VAS_VOICE_REFERENCE` or `assets/vas_reference.wav`."
        )
        run.click(run_ui, inputs=[media, target, source], outputs=[output, summary, details, logs])


# --- Song Dub functions ---

WORKFLOW_LEVELS = [
    "Fast proof",
    "Better musicality",
    "Proper song dub",
]

DEFAULT_PHRASE_TIMING = """id,start,end,beats,original,translation,status
hook_1,12.20,15.80,8,"Example lyric line","Example translation",draft
verse_1,16.00,19.50,8,"Another line here","Another translation",draft
"""


def run_song_dub(
    audio_file,
    target_language,
    source_language,
    lyrics_notes,
    phrase_timing_csv,
    workflow_level,
):
    """Create a song dub workspace with plan and phrase timing."""
    if audio_file is None:
        raise gr.Error("Upload an audio file first.")

    logs: list[str] = []

    def log(msg: str):
        logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

    # Create job folder
    job_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    job_dir = Path("runs/song-dub") / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    log(f"Created job folder: {job_dir}")

    # Copy uploaded file
    audio_path = audio_file if isinstance(audio_file, str) else getattr(audio_file, "name", audio_file)
    source_ext = Path(audio_path).suffix or ".wav"
    source_dest = job_dir / f"source{source_ext}"
    shutil.copy2(audio_path, source_dest)
    log(f"Copied source audio to: {source_dest}")

    # Write phrase timing CSV
    phrase_csv_path = job_dir / "phrase_timing.csv"
    csv_content = phrase_timing_csv.strip() if phrase_timing_csv else DEFAULT_PHRASE_TIMING.strip()
    phrase_csv_path.write_text(csv_content)
    log(f"Wrote phrase timing CSV: {phrase_csv_path}")

    # Parse CSV to count phrases
    lines = csv_content.strip().split("\n")
    phrase_count = len(lines) - 1 if len(lines) > 1 else 0

    # Generate song_dub_plan.md
    plan_content = f"""# Song Dub Plan

**Job ID:** {job_id}
**Created:** {datetime.now().isoformat()}
**Source:** {source_dest.name}
**Source Language:** {source_language}
**Target Language:** {target_language}
**Workflow Level:** {workflow_level}

## Lyrics / Notes

{lyrics_notes or "(No notes provided)"}

## Phrase Timing

- **CSV file:** `phrase_timing.csv`
- **Phrase count:** {phrase_count} phrases

## Workflow Steps

### Level: {workflow_level}

"""
    if workflow_level == "Fast proof":
        plan_content += """1. [ ] Separate stems (Demucs or UVR)
2. [ ] Rough lyrics translation
3. [ ] TTS phrase chunks
4. [ ] Time-stretch and mix over instrumental
5. [ ] Quick listen check

**Note:** Good for checking concept and timing quickly.
"""
    elif workflow_level == "Better musicality":
        plan_content += """1. [ ] Separate stems (Demucs or UVR)
2. [ ] Manual phrase timing alignment
3. [ ] Singable lyrics rewritten for syllables/stress
4. [ ] TTS/SVC chunks with pitch-ish delivery
5. [ ] Apply reverb/compression to blend
6. [ ] Review and iterate

**Note:** Balances quality and effort.
"""
    else:  # Proper song dub
        plan_content += """1. [ ] High-quality UVR stem separation
2. [ ] Precise syllable/phoneme alignment
3. [ ] Extract original F0/pitch contour
4. [ ] Singing voice synthesis/conversion conditioned on pitch and timing
5. [ ] Manual mix pass with EQ/compression/reverb
6. [ ] Full verification listen

**Note:** Requires more tools (SVC/SVS) and manual work.
"""

    plan_content += f"""
## Files in Workspace

- `source{source_ext}` - Original uploaded audio
- `phrase_timing.csv` - Phrase timing sheet (edit this)
- `song_dub_plan.md` - This plan file

## Next Steps

1. Edit `phrase_timing.csv` to add/refine phrase timings
2. Run stem separation (Demucs: `python -m demucs --two-stems=vocals source.wav`)
3. Generate replacement vocals per phrase
4. Mix and verify
"""

    plan_path = job_dir / "song_dub_plan.md"
    plan_path.write_text(plan_content)
    log(f"Wrote song dub plan: {plan_path}")

    # Summary
    summary = f"""Song Dub Workspace Created

Job ID: {job_id}
Location: {job_dir}

Source: {source_dest.name}
Source Language: {source_language}
Target Language: {target_language}
Workflow: {workflow_level}
Phrases: {phrase_count}

Files created:
- song_dub_plan.md
- phrase_timing.csv
- {source_dest.name}
"""

    log("Song dub workspace setup complete")

    return summary, plan_content, "\n".join(logs)


def build_song_dub_tab():
    """Build the Song Dub tab UI."""
    with gr.Column():
        # Header
        gr.HTML("""
            <div class="studio-header">
                <h2>Song Dub</h2>
                <p>Create timed song dubs: translate lyrics while preserving original instrumental, melody, and timing.</p>
            </div>
        """)

        # Copyright caution
        gr.HTML("""
            <div class="caution-box">
                <strong>Copyright Notice:</strong> For copyrighted songs, keep outputs for private experimentation only.
                Do not publish or monetize derivative covers without proper rights/permission.
            </div>
        """)

        with gr.Row():
            # Left column: Inputs
            with gr.Column(scale=6):
                with gr.Group(elem_classes=["card"]):
                    gr.Markdown("### Source Audio")
                    audio_input = gr.File(
                        label="Upload song or audio",
                        file_types=["audio"],
                        type="filepath",
                    )

                    with gr.Row():
                        source_lang = gr.Dropdown(
                            ["Auto"] + LANGUAGE_CHOICES,
                            value="Auto",
                            label="Source language"
                        )
                        target_lang = gr.Dropdown(
                            LANGUAGE_CHOICES[:10],
                            value="English",
                            label="Target language"
                        )

                    gr.Markdown("### Workflow Level")
                    workflow_dropdown = gr.Dropdown(
                        choices=WORKFLOW_LEVELS,
                        value="Fast proof",
                        label="Quality/effort level"
                    )
                    gr.HTML("""
                        <div class="info-box">
                            <strong>Fast proof:</strong> Rough TTS, quick timing check<br>
                            <strong>Better musicality:</strong> Singable lyrics, phrase tuning<br>
                            <strong>Proper song dub:</strong> Full SVC/SVS pipeline (requires additional tools)
                        </div>
                    """)

                with gr.Group(elem_classes=["card"]):
                    gr.Markdown("### Lyrics / Notes")
                    lyrics_input = gr.Textbox(
                        label="Original lyrics or notes",
                        placeholder="Paste original lyrics, translation notes, or any context here...",
                        lines=6,
                    )

                with gr.Group(elem_classes=["card"]):
                    gr.Markdown("### Phrase Timing CSV")
                    gr.HTML("""
                        <div class="info-box">
                            Edit phrase timings below. Format: <code>id,start,end,beats,original,translation,status</code>
                        </div>
                    """)
                    phrase_csv_input = gr.Textbox(
                        label="Phrase timing (CSV format)",
                        value=DEFAULT_PHRASE_TIMING,
                        lines=8,
                        placeholder="id,start,end,beats,original,translation,status\nhook_1,12.20,15.80,8,\"Lyric line\",\"Translation\",draft",
                    )

                create_btn = gr.Button(
                    "Create Song Dub Workspace",
                    variant="primary",
                    elem_classes=["primary-btn"]
                )

            # Right column: Output
            with gr.Column(scale=5):
                with gr.Group(elem_classes=["card"]):
                    gr.Markdown("### Workspace Status")
                    status_output = gr.Textbox(
                        label="Status",
                        lines=12,
                        interactive=False
                    )

                with gr.Group(elem_classes=["card"]):
                    gr.Markdown("### Generated Plan")
                    plan_output = gr.Textbox(
                        label="song_dub_plan.md",
                        lines=20,
                        interactive=False
                    )

        with gr.Accordion("Processing Logs", open=False):
            logs_output = gr.Textbox(
                label="Logs",
                lines=10,
                interactive=False
            )

        # Wire up creation
        create_btn.click(
            fn=run_song_dub,
            inputs=[
                audio_input,
                target_lang,
                source_lang,
                lyrics_input,
                phrase_csv_input,
                workflow_dropdown,
            ],
            outputs=[status_output, plan_output, logs_output]
        )


def build_app():
    with gr.Blocks(title="Vas Voice Studio") as demo:
        with gr.Tabs():
            with gr.Tab("Speech Studio", id="speech-studio"):
                build_speech_studio_tab()
            with gr.Tab("Dubbing", id="dubbing"):
                build_dubbing_tab()
            with gr.Tab("Song Dub", id="song-dub"):
                build_song_dub_tab()
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=os.getenv("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "6386")))
    parser.add_argument("--share", action="store_true", default=os.getenv("GRADIO_SHARE", "0").lower() in {"1", "true", "yes"})
    args = parser.parse_args()
    build_app().launch(server_name=args.host, server_port=args.port, share=args.share, theme=THEME, css=CSS)
