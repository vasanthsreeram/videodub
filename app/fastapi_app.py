"""
FastAPI-based Vas Voice Studio - Replaces Gradio app.

Speech Studio, Dubbing, and Song Dub tabs using FastAPI + HTML/CSS/JS.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# App metadata
APP_VERSION = "2.1.0"
APP_NAME = "Voice Studio"

# Canonical paths
LOCAL_VAS_PROFILE = Path("/Users/admin/.openclaw/workspace/voice/vas-profile")
LOCAL_VAS_REFERENCE = LOCAL_VAS_PROFILE / "vas_reference_verified_2026-06-06_24k.wav"
LOCAL_REF_TEXT = LOCAL_VAS_PROFILE / "ref_text.txt"
REMOTE_VAS_REFERENCE = "/Users/hcserver/Projects/mlx-audio-higgs-test/vas_reference_new.wav"
REMOTE_MEHTAZ_REFERENCE = "/Users/hcserver/Projects/mlx-audio-higgs-test/mehtaz_ref_raw24.wav"
MEHTAZ_REF_TEXT = "Noverse is an AI marking assistant which helps automate marking for all teachers. It's also able to pull all the data from the students' work and give it to teachers so that they know how to teach better."
REMOTE_PROJECT = "/Users/hcserver/Projects/mlx-audio-higgs-test"
REMOTE_VENV = f"{REMOTE_PROJECT}/.venv"
HIGGS_MODEL = "bosonai/higgs-audio-v3-tts-4b"

# V8 reference
V8_REFERENCE_WAV = Path("/Users/admin/.openclaw/workspace-personal-brand/odysseus-harness-fatigue-light-v8/assets/vas_higgs_odysseus_harness.wav")
V8_PREFIX = "<|emotion:elation|><|prosody:expressive_high|><|prosody:speed_fast|>"

# Default script
DEFAULT_SCRIPT = """Good morning everyone. Today we're announcing something we've been working on for a long time. This is a moment we've been building toward, and I couldn't be more excited to share it with all of you."""

# Language choices
LANGUAGE_CHOICES = [
    "English", "Chinese", "Japanese", "Korean", "German", "French", "Russian",
    "Portuguese", "Spanish", "Italian", "Hindi", "Malay", "Indonesian", "Thai", "Vietnamese",
]

# Emotion and prosody options
EMOTIONS = ["none", "elation", "enthusiasm", "neutral", "calm"]
PROSODY_EXPRESSIVE = ["expressive_high", "expressive_medium", "expressive_low"]
PROSODY_SPEED = ["speed_fast", "speed_slow"]
PROSODY_PITCH = ["pitch_high", "pitch_low"]

# Higgs v3 token library - comprehensive definitions
HIGGS_V3_TOKENS = {
    "emotions": {
        "description": "Emotional delivery tokens. Place at start for global effect.",
        "category": "emotion",
        "tokens": [
            {"value": "elation", "label": "Elation", "description": "Joyful, uplifted"},
            {"value": "amusement", "label": "Amusement", "description": "Light, entertained"},
            {"value": "enthusiasm", "label": "Enthusiasm", "description": "Eager, excited"},
            {"value": "determination", "label": "Determination", "description": "Resolute, driven"},
            {"value": "pride", "label": "Pride", "description": "Proud, confident"},
            {"value": "contentment", "label": "Contentment", "description": "Satisfied, peaceful"},
            {"value": "affection", "label": "Affection", "description": "Warm, loving"},
            {"value": "relief", "label": "Relief", "description": "Relieved, eased"},
            {"value": "contemplation", "label": "Contemplation", "description": "Thoughtful, reflective"},
            {"value": "confusion", "label": "Confusion", "description": "Puzzled, uncertain"},
            {"value": "surprise", "label": "Surprise", "description": "Startled, astonished"},
            {"value": "awe", "label": "Awe", "description": "Wonder, amazement"},
            {"value": "longing", "label": "Longing", "description": "Yearning, wistful"},
            {"value": "arousal", "label": "Arousal", "description": "Excited, stimulated"},
            {"value": "anger", "label": "Anger", "description": "Angry, frustrated"},
            {"value": "fear", "label": "Fear", "description": "Scared, anxious"},
            {"value": "disgust", "label": "Disgust", "description": "Repulsed, revolted"},
            {"value": "bitterness", "label": "Bitterness", "description": "Resentful, sour"},
            {"value": "sadness", "label": "Sadness", "description": "Sad, sorrowful"},
            {"value": "shame", "label": "Shame", "description": "Ashamed, embarrassed"},
            {"value": "helplessness", "label": "Helplessness", "description": "Powerless, defeated"},
        ],
    },
    "styles": {
        "description": "Vocal style tokens. Place at start for global effect.",
        "category": "style",
        "tokens": [
            {"value": "singing", "label": "Singing", "description": "Melodic, sung delivery"},
            {"value": "shouting", "label": "Shouting", "description": "Loud, projected"},
            {"value": "whispering", "label": "Whispering", "description": "Soft, hushed"},
        ],
    },
    "prosody_speed": {
        "description": "Speed/pacing tokens. Place at start for global effect.",
        "category": "prosody",
        "tokens": [
            {"value": "speed_very_slow", "label": "Very Slow", "description": "Deliberate, measured"},
            {"value": "speed_slow", "label": "Slow", "description": "Relaxed pace"},
            {"value": "speed_fast", "label": "Fast", "description": "Brisk, energetic"},
            {"value": "speed_very_fast", "label": "Very Fast", "description": "Rapid, urgent"},
        ],
    },
    "prosody_pitch": {
        "description": "Pitch tokens. Changes timbre—discouraged for Vas voice.",
        "category": "prosody",
        "discouraged_for_vas": True,
        "tokens": [
            {"value": "pitch_low", "label": "Low Pitch", "description": "Deeper register"},
            {"value": "pitch_high", "label": "High Pitch", "description": "Higher register"},
        ],
    },
    "prosody_expressive": {
        "description": "Expressiveness tokens. Place at start for global effect.",
        "category": "prosody",
        "tokens": [
            {"value": "expressive_high", "label": "High Expressive", "description": "Dynamic, varied"},
            {"value": "expressive_low", "label": "Low Expressive", "description": "Flat, monotone"},
        ],
    },
    "pauses": {
        "description": "Pause tokens. Insert inline at desired pause points.",
        "category": "prosody",
        "inline": True,
        "tokens": [
            {"value": "pause", "label": "Pause", "description": "Brief pause"},
            {"value": "long_pause", "label": "Long Pause", "description": "Extended pause"},
        ],
    },
    "sfx": {
        "description": "Sound effects. Must be followed by matching onomatopoeia.",
        "category": "sfx",
        "inline": True,
        "requires_onomatopoeia": True,
        "tokens": [
            {"value": "cough", "label": "Cough", "onomatopoeia": "Ahem", "description": "Clears throat"},
            {"value": "laughter", "label": "Laughter", "onomatopoeia": "Haha", "description": "Laughing"},
            {"value": "crying", "label": "Crying", "onomatopoeia": "Boohoo", "description": "Sobbing, tearful"},
            {"value": "screaming", "label": "Screaming", "onomatopoeia": "Ahh", "description": "Loud scream"},
            {"value": "burping", "label": "Burping", "onomatopoeia": "Burp", "description": "Belch"},
            {"value": "humming", "label": "Humming", "onomatopoeia": "Hmm", "description": "Thoughtful hum"},
            {"value": "sigh", "label": "Sigh", "onomatopoeia": "Uh", "description": "Exhale, sigh"},
            {"value": "sniff", "label": "Sniff", "onomatopoeia": "Sff", "description": "Sniffing"},
            {"value": "sneeze", "label": "Sneeze", "onomatopoeia": "Achoo", "description": "Sneezing"},
        ],
    },
}

# Workflow levels for song dub
WORKFLOW_LEVELS = ["Fast proof", "Better musicality", "Proper song dub"]


# ============================================================================
# Voice Profiles
# ============================================================================

@dataclass
class ProfileSettings:
    """Settings for a voice profile."""
    emotion: str = "none"
    style: str = "none"
    prosody_expressive: str = "none"
    prosody_speed: str = "none"
    prosody_pitch: str = "none"
    freeform_tokens: str = ""
    temperature: float = 0.55
    max_new_tokens: int = 2048
    candidate_count: int = 1


@dataclass
class VoiceProfile:
    """A voice profile with settings."""
    id: str
    name: str
    description: str
    settings: ProfileSettings
    reference_audio: str = REMOTE_VAS_REFERENCE
    reference_text: Optional[str] = None
    is_default: bool = False
    experimental: bool = False


# Built-in profiles
VOICE_PROFILES: dict[str, VoiceProfile] = {
    "vas_default": VoiceProfile(
        id="vas_default",
        name="Vas — Natural Anchor",
        description="Clean, neutral delivery. Best for announcements and professional narration.",
        settings=ProfileSettings(
            emotion="none",
            style="none",
            prosody_expressive="none",
            prosody_speed="none",
            prosody_pitch="none",
            freeform_tokens="",
            temperature=0.55,
            max_new_tokens=2048,
            candidate_count=1,
        ),
        is_default=True,
    ),
    "vas_shortform_energy": VoiceProfile(
        id="vas_shortform_energy",
        name="Vas — Short-form Energy",
        description="Energetic, expressive delivery for short-form content. Experimental.",
        settings=ProfileSettings(
            emotion="elation",
            style="none",
            prosody_expressive="expressive_high",
            prosody_speed="speed_fast",
            prosody_pitch="none",
            freeform_tokens="",
            temperature=0.55,
            max_new_tokens=2048,
            candidate_count=1,
        ),
        experimental=True,
    ),
    "mehtaz_experimental": VoiceProfile(
        id="mehtaz_experimental",
        name="Mehtaz — Experimental",
        description="Mehtaz voice profile. Consent recorded; still experimental and needs listening approval.",
        settings=ProfileSettings(
            emotion="enthusiasm",
            style="none",
            prosody_expressive="expressive_high",
            prosody_speed="speed_fast",
            prosody_pitch="none",
            freeform_tokens="",
            temperature=0.55,
            max_new_tokens=2048,
            candidate_count=1,
        ),
        reference_audio=REMOTE_MEHTAZ_REFERENCE,
        reference_text=MEHTAZ_REF_TEXT,
        experimental=True,
    ),
    "vas_calm_contemplative": VoiceProfile(
        id="vas_calm_contemplative",
        name="Vas — Calm & Contemplative",
        description="Thoughtful, measured delivery for reflective content.",
        settings=ProfileSettings(
            emotion="contemplation",
            style="none",
            prosody_expressive="expressive_low",
            prosody_speed="speed_slow",
            prosody_pitch="none",
            freeform_tokens="",
            temperature=0.6,
            max_new_tokens=2048,
            candidate_count=1,
        ),
    ),
}


def profile_to_dict(profile: VoiceProfile) -> dict:
    """Convert a VoiceProfile to a JSON-serializable dict."""
    return {
        "id": profile.id,
        "name": profile.name,
        "description": profile.description,
        "is_default": profile.is_default,
        "experimental": profile.experimental,
        "voice_id": profile.id,
        "settings": asdict(profile.settings),
    }


# Persisted user-created profiles. These are intentionally simple JSON + WAV files
# so profiles created from the browser survive PM2 restarts.
PROFILE_DATA_DIR = Path("data/voice_profiles")
PROFILE_MANIFEST = PROFILE_DATA_DIR / "profiles.json"


def _slugify_profile_id(name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "voice"
    profile_id = base
    i = 2
    while profile_id in VOICE_PROFILES:
        profile_id = f"{base}_{i}"
        i += 1
    return profile_id


def _profile_from_dict(item: dict) -> VoiceProfile:
    settings = ProfileSettings(**{**asdict(ProfileSettings()), **item.get("settings", {})})
    return VoiceProfile(
        id=item["id"],
        name=item.get("name", item["id"]),
        description=item.get("description", "User-created voice profile."),
        settings=settings,
        reference_audio=item.get("reference_audio", REMOTE_VAS_REFERENCE),
        reference_text=item.get("reference_text") or None,
        is_default=bool(item.get("is_default", False)),
        experimental=bool(item.get("experimental", True)),
    )


def load_persisted_profiles() -> None:
    if not PROFILE_MANIFEST.exists():
        return
    try:
        data = json.loads(PROFILE_MANIFEST.read_text())
        for item in data.get("profiles", []):
            profile = _profile_from_dict(item)
            VOICE_PROFILES[profile.id] = profile
    except Exception as e:
        print(f"Warning: failed to load persisted voice profiles: {e}")


def save_persisted_profiles() -> None:
    PROFILE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    user_profiles = []
    for profile in VOICE_PROFILES.values():
        if profile.id.startswith("vas_") or profile.id == "mehtaz_experimental":
            continue
        user_profiles.append({
            "id": profile.id,
            "name": profile.name,
            "description": profile.description,
            "settings": asdict(profile.settings),
            "reference_audio": profile.reference_audio,
            "reference_text": profile.reference_text,
            "is_default": profile.is_default,
            "experimental": profile.experimental,
        })
    PROFILE_MANIFEST.write_text(json.dumps({"profiles": user_profiles}, indent=2))


load_persisted_profiles()


# Runs directory
RUNS_DIR = Path("runs")

# App setup
app = FastAPI(title=APP_NAME, version=APP_VERSION)

# Mount static files and templates
BASE_DIR = Path(__file__).parent
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")
# Avoid Jinja template-cache key issues on bleeding-edge Python builds; templates are tiny.
templates.env.cache = None

# Mount runs directory for serving generated files
RUNS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/runs", StaticFiles(directory=RUNS_DIR), name="runs")


def get_reference_text() -> str:
    """Load the reference text from the canonical file."""
    if LOCAL_REF_TEXT.exists():
        return LOCAL_REF_TEXT.read_text().strip()
    return "You might have heard of Facebook's mind-reading AI, Tribev2, which can predict exactly how your brain reacts."


def get_ssh_password() -> str:
    """Retrieve SSH password from macOS Keychain."""
    result = subprocess.run(
        ["security", "find-generic-password", "-a", "hcserver", "-s", "openclaw/ssh/hcserver/password", "-w"],
        capture_output=True,
        text=True,
        check=True
    )
    return result.stdout.strip()


def run_ssh_command(cmd: str, timeout: int = 300) -> tuple[int, str, str]:
    """Run a command on hcserver via SSH with sshpass."""
    password = get_ssh_password()
    ssh_cmd = [
        "sshpass", "-e",
        "ssh", "-F", "/dev/null",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-p", "22",
        "hcserver@hcserver",
        cmd,
    ]

    try:
        env = os.environ.copy()
        env["SSHPASS"] = password
        proc = subprocess.run(
            ssh_cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "SSH command timed out"
    except Exception as e:
        return -1, "", str(e)


def scp_from_remote(remote_path: str, local_path: Path) -> bool:
    """Copy a file from hcserver to local."""
    password = get_ssh_password()
    scp_cmd = [
        "sshpass", "-e",
        "scp", "-F", "/dev/null",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-P", "22",
        f"hcserver@hcserver:{remote_path}",
        str(local_path),
    ]

    try:
        env = os.environ.copy()
        env["SSHPASS"] = password
        proc = subprocess.run(scp_cmd, capture_output=True, text=True, timeout=60, env=env)
        return proc.returncode == 0
    except Exception:
        return False


def scp_to_remote(local_path: Path, remote_path: str) -> bool:
    """Copy a file from local to hcserver."""
    password = get_ssh_password()
    scp_cmd = [
        "sshpass", "-e",
        "scp", "-F", "/dev/null",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-P", "22",
        str(local_path),
        f"hcserver@hcserver:{remote_path}",
    ]

    try:
        env = os.environ.copy()
        env["SSHPASS"] = password
        proc = subprocess.run(scp_cmd, capture_output=True, text=True, timeout=60, env=env)
        return proc.returncode == 0
    except Exception:
        return False


def build_style_prefix(
    emotion: str,
    prosody_expressive: str,
    prosody_speed: str,
    prosody_pitch: str,
    freeform_tokens: str,
    style: str = "none",
) -> str:
    """Build the Higgs style prefix from components."""
    parts = []
    if emotion and emotion != "none":
        parts.append(f"<|emotion:{emotion}|>")
    if style and style != "none":
        parts.append(f"<|style:{style}|>")
    if prosody_expressive and prosody_expressive != "none":
        parts.append(f"<|prosody:{prosody_expressive}|>")
    if prosody_speed and prosody_speed != "none":
        parts.append(f"<|prosody:{prosody_speed}|>")
    if prosody_pitch and prosody_pitch != "none":
        parts.append(f"<|prosody:{prosody_pitch}|>")
    if freeform_tokens and freeform_tokens.strip():
        parts.append(freeform_tokens.strip())
    return "".join(parts)


def generate_higgs_script(full_text: str, output_filename: str, temperature: float, max_new_tokens: int, reference_audio: str = REMOTE_VAS_REFERENCE, reference_text: Optional[str] = None) -> str:
    """Generate the Python script to run on hcserver for TTS."""
    ref_text = reference_text or get_reference_text()

    script = f'''#!/usr/bin/env python3
"""Auto-generated voice script for Vas Voice Studio."""
import time
import mlx.core as mx
from mlx_audio.audio_io import write as audio_write
from mlx_audio.tts import load

MODEL = {json.dumps(HIGGS_MODEL)}
TEXT = {json.dumps(full_text)}
REF_AUDIO = {json.dumps(reference_audio)}
REF_TEXT = {json.dumps(ref_text)}
OUTPUT_PATH = {json.dumps('/tmp/' + output_filename)}
TEMPERATURE = {float(temperature)}
MAX_NEW_TOKENS = {int(max_new_tokens)}

print(f"Loading Higgs model: {{MODEL}}")
t0 = time.time()
model = load(MODEL)
print(f"Model loaded in {{time.time() - t0:.2f}}s")
print(f"Generating TTS with temp={{TEMPERATURE}}, max_new_tokens={{MAX_NEW_TOKENS}}")
print(f"Text length: {{len(TEXT)}} chars")

t1 = time.time()
try:
    result = next(model.generate(
        text=TEXT,
        ref_audio=REF_AUDIO,
        ref_text=REF_TEXT,
        temperature=TEMPERATURE,
        max_new_tokens=MAX_NEW_TOKENS,
    ))
    audio_write(OUTPUT_PATH, result.audio, result.sample_rate)
    duration = result.audio.shape[0] / result.sample_rate
    print(f"Generated in {{time.time() - t1:.2f}}s, duration={{duration:.2f}}s, saved to {{OUTPUT_PATH}}")
    print("SUCCESS")
finally:
    mx.clear_cache()
'''
    return script


def generate_single_candidate(
    script: str,
    prefix: str,
    temperature: float,
    max_new_tokens: int,
    job_dir: Path,
    candidate_id: str,
    reference_audio: str = REMOTE_VAS_REFERENCE,
    reference_text: Optional[str] = None,
) -> dict:
    """Generate a single TTS candidate using Higgs.

    On hcserver, run the Higgs/MLX script locally. On other hosts, fall back to
    SSH/SCP into hcserver for development. No Qwen/generic TTS is used.
    """
    import tempfile

    full_text = prefix + script if prefix else script
    output_filename = f"higgs_tts_{candidate_id}.wav"
    remote_script_path = f"/tmp/higgs_gen_{candidate_id}.py"
    remote_output_path = f"/tmp/{output_filename}"
    local_wav = job_dir / f"candidate_{candidate_id}.wav"
    local_mp3 = job_dir / f"candidate_{candidate_id}.mp3"
    running_on_hcserver = Path(REMOTE_PROJECT).exists() and os.getenv("USER") == "hcserver"

    logs = []
    result = {
        "candidate_id": candidate_id,
        "temperature": temperature,
        "prefix": prefix,
        "full_text": full_text,
        "success": False,
        "elapsed_s": 0,
        "wav_url": None,
        "mp3_url": None,
        "error": None,
        "logs": logs,
        "reference_profile_audio": reference_audio,
    }

    try:
        script_content = generate_higgs_script(full_text, output_filename, temperature, max_new_tokens, reference_audio, reference_text)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(script_content)
            local_script = Path(f.name)

        logs.append(f"[{candidate_id}] Preparing voice generation script...")
        if running_on_hcserver:
            shutil.copy2(local_script, remote_script_path)
        else:
            if not scp_to_remote(local_script, remote_script_path):
                result["error"] = "Failed to upload script to hcserver"
                return result
        local_script.unlink(missing_ok=True)

        logs.append(f"[{candidate_id}] Running voice generation (temp={temperature})...")
        t0 = time.time()
        run_cmd = f"source {REMOTE_VENV}/bin/activate && python {remote_script_path}"

        if running_on_hcserver:
            proc = subprocess.run(
                run_cmd,
                shell=True,
                executable="/bin/zsh",
                cwd=REMOTE_PROJECT,
                capture_output=True,
                text=True,
                timeout=600,
            )
            rc, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
        else:
            rc, stdout, stderr = run_ssh_command(run_cmd, timeout=600)

        result["elapsed_s"] = time.time() - t0
        logs.extend([line for line in stdout.split("\n") if line])
        if stderr:
            logs.extend([line for line in stderr.split("\n") if line])

        if rc != 0 or "SUCCESS" not in stdout:
            result["error"] = f"Voice generation failed (rc={rc})"
            return result

        logs.append(f"[{candidate_id}] Collecting generated audio...")
        if running_on_hcserver:
            if not Path(remote_output_path).exists():
                result["error"] = "Generated audio missing on hcserver"
                return result
            shutil.copy2(remote_output_path, local_wav)
        else:
            if not scp_from_remote(remote_output_path, local_wav):
                result["error"] = "Failed to download generated audio"
                return result

        rel_path = str(job_dir.relative_to(RUNS_DIR))
        result["wav_url"] = f"/runs/{rel_path}/candidate_{candidate_id}.wav"

        if shutil.which("ffmpeg"):
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(local_wav), "-codec:a", "libmp3lame", "-q:a", "2", str(local_mp3)],
                    capture_output=True,
                    timeout=30,
                )
                if local_mp3.exists():
                    result["mp3_url"] = f"/runs/{rel_path}/candidate_{candidate_id}.mp3"
            except Exception as e:
                logs.append(f"[{candidate_id}] MP3 conversion skipped: {e}")

        result["success"] = True
        logs.append(f"[{candidate_id}] Success! Generated in {result['elapsed_s']:.1f}s")

    except Exception as e:
        result["error"] = str(e)
        logs.append(f"[{candidate_id}] Error: {e}")

    return result


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serve the main UI."""
    # Prepare profiles for template
    profiles_list = [profile_to_dict(p) for p in VOICE_PROFILES.values()]
    default_profile = next((p for p in profiles_list if p["is_default"]), profiles_list[0] if profiles_list else None)

    return templates.TemplateResponse(request, "index.html", {
        "app_name": APP_NAME,
        "app_version": APP_VERSION,
        "default_script": DEFAULT_SCRIPT,
        "emotions": EMOTIONS,
        "prosody_expressive": PROSODY_EXPRESSIVE,
        "prosody_speed": PROSODY_SPEED,
        "prosody_pitch": PROSODY_PITCH,
        "language_choices": LANGUAGE_CHOICES,
        "workflow_levels": WORKFLOW_LEVELS,
        "v8_prefix": V8_PREFIX,
        "ref_text": get_reference_text()[:80] + "...",
        "local_vas_profile": str(LOCAL_VAS_PROFILE),
        "local_vas_reference": REMOTE_VAS_REFERENCE,
        "higgs_model": HIGGS_MODEL,
        "higgs_tokens": HIGGS_V3_TOKENS,
        "profiles": profiles_list,
        "default_profile": default_profile,
    })


@app.get("/api/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "host": os.uname().nodename,
        "app": APP_NAME,
        "version": APP_VERSION,
        "model": HIGGS_MODEL,
        "ref_path": REMOTE_VAS_REFERENCE,
        "v8_ref_exists": V8_REFERENCE_WAV.exists(),
    }


@app.get("/api/voice/profiles")
async def voice_profiles():
    """Return available voice profiles with their settings."""
    profiles_list = [profile_to_dict(p) for p in VOICE_PROFILES.values()]
    default_profile = next((p for p in profiles_list if p["is_default"]), None)
    return {
        "profiles": profiles_list,
        "default_profile_id": default_profile["id"] if default_profile else None,
    }


@app.get("/api/voice/profiles/{profile_id}")
async def get_voice_profile(profile_id: str):
    """Return a specific voice profile by ID."""
    if profile_id not in VOICE_PROFILES:
        raise HTTPException(status_code=404, detail=f"Profile not found: {profile_id}")
    return profile_to_dict(VOICE_PROFILES[profile_id])


@app.post("/api/voice/profiles")
async def create_voice_profile(
    name: str = Form(...),
    reference_text: str = Form(...),
    description: str = Form("User-created voice profile."),
    audio: UploadFile = File(...),
):
    """Create a user voice profile from a recorded/uploaded browser audio blob."""
    clean_name = name.strip()
    clean_ref_text = reference_text.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Profile name is required")
    if not clean_ref_text:
        raise HTTPException(status_code=400, detail="Reference transcript is required")

    profile_id = _slugify_profile_id(clean_name)
    profile_dir = PROFILE_DATA_DIR / profile_id
    profile_dir.mkdir(parents=True, exist_ok=True)

    suffix = Path(audio.filename or "recording.webm").suffix or ".webm"
    raw_path = profile_dir / f"source{suffix}"
    wav_path = profile_dir / "reference.wav"
    raw_path.write_bytes(await audio.read())

    if not raw_path.exists() or raw_path.stat().st_size == 0:
        raise HTTPException(status_code=400, detail="Recorded audio was empty")

    if shutil.which("ffmpeg"):
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_path), "-t", "30", "-ac", "1", "-ar", "24000", str(wav_path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0 or not wav_path.exists():
            raise HTTPException(status_code=400, detail=f"Could not process recorded audio: {proc.stderr[-500:]}")
    else:
        # Last-resort fallback. Most deployments should have ffmpeg.
        wav_path = raw_path

    profile = VoiceProfile(
        id=profile_id,
        name=clean_name,
        description=description.strip() or "User-created voice profile.",
        settings=ProfileSettings(
            emotion="none",
            style="none",
            prosody_expressive="none",
            prosody_speed="none",
            prosody_pitch="none",
            freeform_tokens="",
            temperature=0.55,
            max_new_tokens=2048,
            candidate_count=1,
        ),
        reference_audio=str(wav_path.resolve()),
        reference_text=clean_ref_text,
        experimental=True,
    )
    VOICE_PROFILES[profile_id] = profile
    save_persisted_profiles()

    return {
        "ok": True,
        "profile": profile_to_dict(profile),
        "reference_audio": profile.reference_audio,
        "source_audio_bytes": raw_path.stat().st_size,
    }


@app.get("/api/higgs/tokens")
async def higgs_tokens():
    """Return the Higgs v3 token library for the UI."""
    return {
        "version": "higgs-audio-v3",
        "tokens": HIGGS_V3_TOKENS,
        "usage": {
            "global_tokens": "Place emotion, style, speed, pitch, expressive at start of script.",
            "inline_tokens": "Insert pauses and SFX mid-utterance at cursor position.",
            "sfx_rule": "Every SFX token must be immediately followed by its onomatopoeia.",
            "pitch_warning": "Pitch tokens alter timbre and are discouraged for Vas voice.",
        },
    }


@app.post("/api/speech/generate")
async def speech_generate(
    script: str = Form(...),
    emotion: str = Form("none"),
    prosody_expressive: str = Form("none"),
    prosody_speed: str = Form("none"),
    prosody_pitch: str = Form("none"),
    freeform_tokens: str = Form(""),
    style: str = Form("none"),
    temperature: float = Form(0.55),
    max_new_tokens: int = Form(2048),
    candidate_count: int = Form(3),
    preset: str = Form("custom"),
    # Profile support
    profile_id: Optional[str] = Form(None),
    # Final prompt override support
    use_final_prompt_override: str = Form("0"),
    final_prompt: Optional[str] = Form(None),
):
    """Generate speech candidates."""
    if not script or not script.strip():
        raise HTTPException(status_code=400, detail="Script is required")

    # Parse override flag
    final_prompt_override_active = use_final_prompt_override in ("1", "true", "True", "yes")

    # Limit candidate count
    candidate_count = max(1, min(3, candidate_count))

    # Create job directory
    job_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    job_dir = RUNS_DIR / "speech-studio" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    # Build prefix from style controls
    prefix = build_style_prefix(emotion, prosody_expressive, prosody_speed, prosody_pitch, freeform_tokens, style)

    # Determine the effective script to use
    # If final_prompt override is active and provided, use it directly (ignore prefix+script)
    if final_prompt_override_active and final_prompt:
        effective_script = final_prompt
        effective_prefix = ""  # Prefix is already embedded in final_prompt
    else:
        effective_script = script.strip()
        effective_prefix = prefix

    # Determine temperature variations
    if candidate_count == 1:
        temps = [temperature]
    elif preset == "v8_full":
        temps = [temperature] * candidate_count
    else:
        base = temperature
        if candidate_count == 2:
            temps = [base, min(0.95, base + 0.05)]
        else:
            temps = [base, min(0.95, base + 0.05), max(0.45, base - 0.05)][:candidate_count]

    # Resolve profile info/reference before generation
    selected_profile = VOICE_PROFILES.get(profile_id or "") or next((p for p in VOICE_PROFILES.values() if p.is_default), None)
    profile_name = selected_profile.name if selected_profile else None
    reference_audio = selected_profile.reference_audio if selected_profile else REMOTE_VAS_REFERENCE
    reference_text = selected_profile.reference_text if selected_profile and selected_profile.reference_text else get_reference_text()

    candidate_labels = ["A", "B", "C"]
    results = []

    for i, temp in enumerate(temps):
        label = candidate_labels[i] if i < len(candidate_labels) else f"X{i}"
        result = generate_single_candidate(
            script=effective_script,
            prefix=effective_prefix,
            temperature=temp,
            max_new_tokens=max_new_tokens,
            job_dir=job_dir,
            candidate_id=label,
            reference_audio=reference_audio,
            reference_text=reference_text,
        )
        results.append(result)

    # Write metadata
    metadata = {
        "job_id": job_id,
        "created": datetime.now().isoformat(),
        "script": script,
        "preset": preset,
        "profile_id": profile_id,
        "profile_name": profile_name,
        "reference_audio": reference_audio,
        "prefix": prefix,
        "style": style,
        "emotion": emotion,
        "prosody_expressive": prosody_expressive,
        "prosody_speed": prosody_speed,
        "prosody_pitch": prosody_pitch,
        "freeform_tokens": freeform_tokens,
        "base_temperature": temperature,
        "max_new_tokens": max_new_tokens,
        "candidate_count": candidate_count,
        "final_prompt_override": final_prompt_override_active,
        "final_prompt_used": final_prompt if final_prompt_override_active else None,
        "results": results,
    }
    (job_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    return {
        "job_id": job_id,
        "job_dir": str(job_dir),
        "profile_id": profile_id,
        "profile_name": profile_name,
        "prefix": effective_prefix,
        "configured_prefix": prefix,
        "final_prompt_override": final_prompt_override_active,
        "model_input": effective_script if final_prompt_override_active else effective_prefix + effective_script,
        "candidates": results,
    }


@app.post("/api/dub/prepare")
async def dub_prepare(
    file: UploadFile = File(...),
    source_language: str = Form("Auto"),
    target_language: str = Form("Chinese"),
    asr_mode: str = Form("placeholder"),
):
    """
    Prepare a dubbing job: save uploaded file, extract audio if video.
    ASR is placeholder/manual for now; voice generation uses the configured local engine.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="File is required")

    # Create job directory
    job_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    job_dir = RUNS_DIR / "dubbing" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    # Save uploaded file
    suffix = Path(file.filename).suffix.lower() or ".bin"
    input_path = job_dir / f"input{suffix}"
    with open(input_path, "wb") as f:
        content = await file.read()
        f.write(content)

    # Extract audio if video
    audio_path = job_dir / "source_audio.wav"
    if suffix in {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}:
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(input_path), "-vn", "-ac", "1", "-ar", "16000", str(audio_path)],
                capture_output=True,
                timeout=120,
                check=True
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Audio extraction failed: {e}")
    elif suffix in {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac"}:
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(input_path), "-ac", "1", "-ar", "16000", str(audio_path)],
                capture_output=True,
                timeout=60,
                check=True
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Audio conversion failed: {e}")
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

    # Placeholder transcript
    transcript = "(ASR placeholder - manual transcript required)"
    if asr_mode == "placeholder":
        transcript = "(ASR not implemented yet. Please provide transcript manually.)"

    # Write metadata
    metadata = {
        "job_id": job_id,
        "created": datetime.now().isoformat(),
        "source_file": file.filename,
        "source_language": source_language,
        "target_language": target_language,
        "asr_mode": asr_mode,
        "transcript": transcript,
        "status": "prepared",
    }
    (job_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    return {
        "job_id": job_id,
        "job_dir": str(job_dir),
        "audio_extracted": audio_path.exists(),
        "transcript": transcript,
        "message": "Job prepared. Edit transcript and submit for voice generation.",
    }


@app.post("/api/dub/generate")
async def dub_generate(
    job_id: str = Form(...),
    target_script: str = Form(...),
    emotion: str = Form("none"),
    prosody_expressive: str = Form("none"),
    prosody_speed: str = Form("none"),
    prosody_pitch: str = Form("none"),
    freeform_tokens: str = Form(""),
    style: str = Form("none"),
    temperature: float = Form(0.55),
    max_new_tokens: int = Form(2048),
    # Final prompt override support
    use_final_prompt_override: str = Form("0"),
    final_prompt: Optional[str] = Form(None),
):
    """Generate dubbed audio using the configured voice engine (no Qwen TTS)."""
    if not target_script or not target_script.strip():
        raise HTTPException(status_code=400, detail="Target script is required")

    job_dir = RUNS_DIR / "dubbing" / job_id
    if not job_dir.exists():
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    # Parse override flag
    final_prompt_override_active = use_final_prompt_override in ("1", "true", "True", "yes")

    # Build prefix
    prefix = build_style_prefix(emotion, prosody_expressive, prosody_speed, prosody_pitch, freeform_tokens, style)

    # Determine effective script
    if final_prompt_override_active and final_prompt:
        effective_script = final_prompt
        effective_prefix = ""
    else:
        effective_script = target_script.strip()
        effective_prefix = prefix

    # Generate single candidate
    result = generate_single_candidate(
        script=effective_script,
        prefix=effective_prefix,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        job_dir=job_dir,
        candidate_id="dub"
    )

    # Update metadata
    metadata_path = job_dir / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
    else:
        metadata = {}

    metadata["dub_result"] = result
    metadata["status"] = "completed" if result["success"] else "failed"
    metadata["dub_generated"] = datetime.now().isoformat()
    metadata["final_prompt_override"] = final_prompt_override_active
    metadata["final_prompt_used"] = final_prompt if final_prompt_override_active else None
    metadata_path.write_text(json.dumps(metadata, indent=2))

    return {
        "job_id": job_id,
        "success": result["success"],
        "wav_url": result.get("wav_url"),
        "mp3_url": result.get("mp3_url"),
        "error": result.get("error"),
        "elapsed_s": result.get("elapsed_s"),
        "final_prompt_override": final_prompt_override_active,
    }


@app.post("/api/song-dub/create")
async def song_dub_create(
    file: UploadFile = File(...),
    source_language: str = Form("Auto"),
    target_language: str = Form("English"),
    lyrics_notes: str = Form(""),
    phrase_timing_csv: str = Form(""),
    workflow_level: str = Form("Fast proof"),
):
    """Create a song dub workspace with plan and phrase timing."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Audio file is required")

    # Create job directory
    job_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    job_dir = RUNS_DIR / "song-dub" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    # Save uploaded file
    suffix = Path(file.filename).suffix.lower() or ".wav"
    source_dest = job_dir / f"source{suffix}"
    with open(source_dest, "wb") as f:
        content = await file.read()
        f.write(content)

    # Write phrase timing CSV
    default_csv = """id,start,end,beats,original,translation,status
hook_1,12.20,15.80,8,"Example lyric line","Example translation",draft
verse_1,16.00,19.50,8,"Another line here","Another translation",draft
"""
    csv_content = phrase_timing_csv.strip() if phrase_timing_csv else default_csv.strip()
    phrase_csv_path = job_dir / "phrase_timing.csv"
    phrase_csv_path.write_text(csv_content)

    # Parse CSV to count phrases
    lines = csv_content.strip().split("\n")
    phrase_count = len(lines) - 1 if len(lines) > 1 else 0

    # Generate plan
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
3. [ ] Voice phrase chunks
4. [ ] Time-stretch and mix over instrumental
5. [ ] Quick listen check
"""
    elif workflow_level == "Better musicality":
        plan_content += """1. [ ] Separate stems (Demucs or UVR)
2. [ ] Manual phrase timing alignment
3. [ ] Singable lyrics rewritten for syllables/stress
4. [ ] Voice/SVC chunks with pitch-ish delivery
5. [ ] Apply reverb/compression to blend
6. [ ] Review and iterate
"""
    else:
        plan_content += """1. [ ] High-quality UVR stem separation
2. [ ] Precise syllable/phoneme alignment
3. [ ] Extract original F0/pitch contour
4. [ ] Singing voice synthesis + SVC
5. [ ] Manual mix pass with EQ/compression/reverb
6. [ ] Full verification listen
"""

    plan_content += f"""
## Files in Workspace

- `source{suffix}` - Original uploaded audio
- `phrase_timing.csv` - Phrase timing sheet (edit this)
- `song_dub_plan.md` - This plan file

## Next Steps

1. Edit `phrase_timing.csv` to add/refine phrase timings
2. Run stem separation (Demucs: `python -m demucs --two-stems=vocals source.wav`)
3. Generate replacement vocals per phrase using the selected voice profile
4. Mix and verify
"""

    plan_path = job_dir / "song_dub_plan.md"
    plan_path.write_text(plan_content)

    # Write metadata
    metadata = {
        "job_id": job_id,
        "created": datetime.now().isoformat(),
        "source_file": file.filename,
        "source_language": source_language,
        "target_language": target_language,
        "workflow_level": workflow_level,
        "phrase_count": phrase_count,
        "status": "workspace_created",
    }
    (job_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    return {
        "job_id": job_id,
        "job_dir": str(job_dir),
        "source_file": source_dest.name,
        "phrase_count": phrase_count,
        "workflow_level": workflow_level,
        "plan": plan_content,
        "message": "Song dub workspace created successfully.",
    }


@app.get("/api/files/{job_type}/{job_id}/{filename}")
async def get_file(job_type: str, job_id: str, filename: str):
    """Serve generated files safely."""
    # Validate path components
    if ".." in job_id or ".." in filename or "/" in job_id or "/" in filename:
        raise HTTPException(status_code=400, detail="Invalid path")

    file_path = RUNS_DIR / job_type / job_id / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(file_path)


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=6386)
