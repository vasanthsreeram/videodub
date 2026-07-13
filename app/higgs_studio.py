"""
Higgs Audio Speech Studio - Voice generation for Vas using Higgs/MLX on hcserver.

This module provides remote TTS generation via SSH to hcserver, specifically
for tuning Vas voice profiles with temperature/style controls and A/B/C candidates.

Safety constraints:
- Uses Higgs/MLX only (bosonai/higgs-audio-v3-tts-4b), NOT Qwen/generic TTS
- Remote execution on hcserver only
- No pitch/formant/speed-fit audio manipulation
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

# Canonical paths
LOCAL_VAS_PROFILE = Path("/Users/admin/.openclaw/workspace/voice/vas-profile")
LOCAL_VAS_REFERENCE = LOCAL_VAS_PROFILE / "vas_reference_verified_2026-06-06_24k.wav"
LOCAL_REF_TEXT = LOCAL_VAS_PROFILE / "ref_text.txt"
REMOTE_VAS_REFERENCE = "/Users/hcserver/Projects/mlx-audio-higgs-test/vas_reference_new.wav"
REMOTE_PROJECT = "/Users/hcserver/Projects/mlx-audio-higgs-test"
REMOTE_VENV = f"{REMOTE_PROJECT}/.venv"
HIGGS_MODEL = "bosonai/higgs-audio-v3-tts-4b"

# V8 reference
V8_REFERENCE_WAV = Path("/Users/admin/.openclaw/workspace-personal-brand/odysseus-harness-fatigue-light-v8/assets/vas_higgs_odysseus_harness.wav")
V8_PREFIX = "<|emotion:elation|><|prosody:expressive_high|><|prosody:speed_fast|>"

# WWDC sample text
DEFAULT_SCRIPT = """Good morning everyone. Today we're announcing something we've been working on for a long time. This is a moment we've been building toward, and I couldn't be more excited to share it with all of you."""

# Emotion and prosody options
EMOTIONS = ["none", "elation", "enthusiasm", "neutral", "calm"]
PROSODY_EXPRESSIVE = ["none", "expressive_high", "expressive_medium", "expressive_low"]


@dataclass
class GenerationConfig:
    """Configuration for a single TTS generation."""
    script: str
    temperature: float = 0.55
    max_new_tokens: int = 2048
    emotion: str = "none"
    expressive_high: bool = False
    speed_fast: bool = False
    freeform_tokens: str = ""

    def build_prefix(self) -> str:
        """Build the style prefix tokens."""
        parts = []
        if self.emotion and self.emotion != "none":
            parts.append(f"<|emotion:{self.emotion}|>")
        if self.expressive_high:
            parts.append("<|prosody:expressive_high|>")
        if self.speed_fast:
            parts.append("<|prosody:speed_fast|>")
        if self.freeform_tokens.strip():
            parts.append(self.freeform_tokens.strip())
        return "".join(parts)

    def build_full_text(self) -> str:
        """Build the full text with prefix."""
        prefix = self.build_prefix()
        if prefix:
            return prefix + self.script
        return self.script


@dataclass
class GenerationResult:
    """Result of a TTS generation."""
    candidate_id: str
    temperature: float
    prefix: str
    full_text: str
    local_wav: Optional[Path] = None
    local_mp3: Optional[Path] = None
    elapsed_s: float = 0.0
    success: bool = False
    error: Optional[str] = None
    logs: list[str] = field(default_factory=list)


def get_ssh_password() -> str:
    """Retrieve SSH password from macOS Keychain."""
    result = subprocess.run(
        ["security", "find-generic-password", "-a", "hcserver", "-s", "openclaw/ssh/hcserver/password", "-w"],
        capture_output=True,
        text=True,
        check=True
    )
    return result.stdout.strip()


def run_ssh_command(cmd: str, log: Callable[[str], None] = print, timeout: int = 300) -> tuple[int, str, str]:
    """Run a command on hcserver via SSH with sshpass.

    Uses SSHPASS env instead of putting the password in argv.
    """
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

    log("[SSH] Running command on hcserver...")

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


def scp_from_remote(remote_path: str, local_path: Path, log: Callable[[str], None] = print) -> bool:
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

    log("[SCP] Pulling file from hcserver...")

    try:
        env = os.environ.copy()
        env["SSHPASS"] = password
        proc = subprocess.run(scp_cmd, capture_output=True, text=True, timeout=60, env=env)
        return proc.returncode == 0
    except Exception as e:
        log(f"[SCP] Error: {e}")
        return False


def scp_to_remote(local_path: Path, remote_path: str, log: Callable[[str], None] = print) -> bool:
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

    log("[SCP] Pushing file to hcserver...")

    try:
        env = os.environ.copy()
        env["SSHPASS"] = password
        proc = subprocess.run(scp_cmd, capture_output=True, text=True, timeout=60, env=env)
        return proc.returncode == 0
    except Exception as e:
        log(f"[SCP] Error: {e}")
        return False


def generate_remote_tts_script(config: GenerationConfig, output_filename: str) -> str:
    """Generate the Python script to run on hcserver for TTS.

    This uses the exact MLX/Higgs API that produced the V8-approved Vas audio:
    `load(...)` + `model.generate(... ref_audio=..., ref_text=...)` + `audio_write(...)`.
    """
    full_text = config.build_full_text()
    ref_text = get_reference_text()

    script = f'''#!/usr/bin/env python3
"""Auto-generated TTS script for Higgs Audio / Vas Speech Studio."""
import time
import traceback
import mlx.core as mx
from mlx_audio.audio_io import write as audio_write
from mlx_audio.tts import load

MODEL = {json.dumps(HIGGS_MODEL)}
TEXT = {json.dumps(full_text)}
REF_AUDIO = {json.dumps(REMOTE_VAS_REFERENCE)}
REF_TEXT = {json.dumps(ref_text)}
OUTPUT_PATH = {json.dumps('/tmp/' + output_filename)}
TEMPERATURE = {float(config.temperature)}
MAX_NEW_TOKENS = {int(config.max_new_tokens)}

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


def generate_candidate(
    config: GenerationConfig,
    job_dir: Path,
    candidate_id: str,
    log: Callable[[str], None] = print
) -> GenerationResult:
    """Generate a single TTS candidate on hcserver."""
    result = GenerationResult(
        candidate_id=candidate_id,
        temperature=config.temperature,
        prefix=config.build_prefix(),
        full_text=config.build_full_text()
    )

    output_filename = f"higgs_tts_{candidate_id}.wav"
    remote_script_path = f"/tmp/higgs_gen_{candidate_id}.py"
    remote_output_path = f"/tmp/{output_filename}"
    local_wav = job_dir / f"candidate_{candidate_id}.wav"
    local_mp3 = job_dir / f"candidate_{candidate_id}.mp3"

    try:
        # Generate and upload the script
        script_content = generate_remote_tts_script(config, output_filename)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(script_content)
            local_script = Path(f.name)

        log(f"[{candidate_id}] Uploading generation script...")
        if not scp_to_remote(local_script, remote_script_path, log):
            result.error = "Failed to upload script to hcserver"
            return result

        local_script.unlink()

        # Run the script on hcserver
        log(f"[{candidate_id}] Running TTS generation (temp={config.temperature})...")
        t0 = time.time()

        run_cmd = f"source {REMOTE_VENV}/bin/activate && python {remote_script_path}"
        rc, stdout, stderr = run_ssh_command(run_cmd, log, timeout=600)

        result.elapsed_s = time.time() - t0
        result.logs.extend(stdout.split('\n'))
        if stderr:
            result.logs.extend(stderr.split('\n'))

        if rc != 0 or "SUCCESS" not in stdout:
            result.error = f"TTS generation failed (rc={rc})"
            log(f"[{candidate_id}] Generation failed: {stderr or stdout}")
            return result

        # Pull the WAV file
        log(f"[{candidate_id}] Pulling generated audio...")
        if not scp_from_remote(remote_output_path, local_wav, log):
            result.error = "Failed to download generated audio"
            return result

        result.local_wav = local_wav

        # Convert to MP3 if ffmpeg available
        if shutil.which("ffmpeg"):
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(local_wav), "-codec:a", "libmp3lame", "-q:a", "2", str(local_mp3)],
                    capture_output=True,
                    timeout=30
                )
                if local_mp3.exists():
                    result.local_mp3 = local_mp3
            except Exception as e:
                log(f"[{candidate_id}] MP3 conversion skipped: {e}")

        result.success = True
        log(f"[{candidate_id}] Success! Generated in {result.elapsed_s:.1f}s")

    except Exception as e:
        result.error = str(e)
        log(f"[{candidate_id}] Error: {e}")

    return result


def generate_candidates(
    config: GenerationConfig,
    candidate_count: int = 3,
    preset: str = "custom",
    log: Callable[[str], None] = print
) -> tuple[Path, list[GenerationResult], str]:
    """
    Generate multiple TTS candidates with controlled variation.

    For count > 1, varies temperature slightly around the chosen temp
    (e.g., temp, temp+0.05, temp-0.05) unless preset is V8.
    """
    # Create job directory
    job_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    job_dir = Path("runs/speech-studio") / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    log(f"Job ID: {job_id}")
    log(f"Job dir: {job_dir}")

    results: list[GenerationResult] = []
    summary_lines = [
        f"Job: {job_id}",
        f"Preset: {preset}",
        f"Base temp: {config.temperature}",
        f"Candidates: {candidate_count}",
        f"Prefix: {config.build_prefix() or '(none)'}",
        ""
    ]

    # Determine temperature variations
    if candidate_count == 1:
        temps = [config.temperature]
    elif preset == "v8_full":
        # V8 preset: use exact temp for all
        temps = [config.temperature] * candidate_count
    else:
        # Controlled variation around base temp
        base = config.temperature
        if candidate_count == 2:
            temps = [base, min(0.95, base + 0.05)]
        else:  # 3+
            temps = [
                base,
                min(0.95, base + 0.05),
                max(0.45, base - 0.05)
            ][:candidate_count]

    candidate_labels = ["A", "B", "C"]

    for i, temp in enumerate(temps):
        label = candidate_labels[i] if i < len(candidate_labels) else f"X{i}"

        # Create config variant with this temperature
        variant_config = GenerationConfig(
            script=config.script,
            temperature=temp,
            max_new_tokens=config.max_new_tokens,
            emotion=config.emotion,
            expressive_high=config.expressive_high,
            speed_fast=config.speed_fast,
            freeform_tokens=config.freeform_tokens
        )

        log(f"\n--- Generating candidate {label} (temp={temp:.2f}) ---")
        result = generate_candidate(variant_config, job_dir, label, log)
        results.append(result)

        status = "✓" if result.success else "✗"
        summary_lines.append(f"  {label}: temp={temp:.2f} {status} ({result.elapsed_s:.1f}s)")
        if result.error:
            summary_lines.append(f"      Error: {result.error}")

    summary = "\n".join(summary_lines)

    # Write summary to job dir
    (job_dir / "summary.txt").write_text(summary)

    return job_dir, results, summary


# Preset configurations
PRESETS = {
    "a_anchor": GenerationConfig(
        script=DEFAULT_SCRIPT,
        temperature=0.55,
        emotion="none",
        expressive_high=False,
        speed_fast=False,
    ),
    "v8_full": GenerationConfig(
        script=DEFAULT_SCRIPT,
        temperature=0.55,
        emotion="elation",
        expressive_high=True,
        speed_fast=True,
    ),
    "identity_mild": GenerationConfig(
        script=DEFAULT_SCRIPT,
        temperature=0.8,
        emotion="none",
        expressive_high=False,
        speed_fast=False,
    ),
}


def get_preset(name: str) -> GenerationConfig:
    """Get a preset configuration by name."""
    return PRESETS.get(name, PRESETS["a_anchor"])


def get_reference_text() -> str:
    """Load the reference text from the canonical file."""
    if LOCAL_REF_TEXT.exists():
        return LOCAL_REF_TEXT.read_text().strip()
    return "(Reference text file not found)"


def check_v8_reference_exists() -> bool:
    """Check if the V8 reference WAV exists."""
    return V8_REFERENCE_WAV.exists()


def get_v8_reference_path() -> Optional[Path]:
    """Get the V8 reference WAV path if it exists."""
    return V8_REFERENCE_WAV if V8_REFERENCE_WAV.exists() else None
