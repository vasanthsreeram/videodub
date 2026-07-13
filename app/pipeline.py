from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import soundfile as sf

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

LANGUAGE_CHOICES = [
    "English", "Chinese", "Japanese", "Korean", "German", "French", "Russian",
    "Portuguese", "Spanish", "Italian", "Hindi", "Malay", "Indonesian", "Thai", "Vietnamese",
]

SUPPORTED_TTS_LANGUAGES = {
    "Chinese", "English", "Japanese", "Korean", "German", "French", "Russian",
    "Portuguese", "Spanish", "Italian",
}

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac", ".webm"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


@dataclass
class PipelineConfig:
    workdir: Path = Path(os.getenv("DUB_WORKDIR", "runs"))
    asr_model: str = os.getenv("QWEN_ASR_MODEL", "Qwen/Qwen3-ASR-0.6B")
    tts_model: str = os.getenv("QWEN_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    deepseek_base_url: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    deepseek_model: str = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    voice_reference: Path = Path(os.getenv("VAS_VOICE_REFERENCE", "assets/vas_reference.wav"))


def run_cmd(cmd: list[str], cwd: Optional[Path] = None, env: Optional[dict] = None, log: Callable[[str], None] = print) -> None:
    log("$ " + " ".join(map(str, cmd)))
    p = subprocess.Popen(cmd, cwd=str(cwd) if cwd else None, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        log(line.rstrip())
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")


def ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=nk=1:nw=1", str(path)
    ], text=True).strip()
    return float(out)


def normalize_input_audio(input_path: Path, wav: Path, log=print) -> float:
    suffix = input_path.suffix.lower()
    if suffix not in AUDIO_EXTENSIONS | VIDEO_EXTENSIONS:
        log(f"Input extension {suffix or '<none>'} is not recognized; trying ffmpeg anyway.")
    run_cmd(["ffmpeg", "-y", "-i", str(input_path), "-vn", "-ac", "1", "-ar", "16000", str(wav)], log=log)
    return ffprobe_duration(wav)


def normalize_reference_audio(src: Path, out_wav: Path, max_seconds: float = 25.0, log=print) -> None:
    if not src.exists():
        raise RuntimeError(
            f"Voice reference not found: {src}. Set VAS_VOICE_REFERENCE or place Vas's reference clip at assets/vas_reference.wav."
        )
    run_cmd(["ffmpeg", "-y", "-i", str(src), "-t", f"{max_seconds:.3f}", "-ac", "1", "-ar", "16000", str(out_wav)], log=log)


def transcribe_qwen(audio: Path, language: Optional[str], cfg: PipelineConfig, log=print) -> tuple[str, str]:
    import torch
    from qwen_asr import Qwen3ASRModel

    log(f"Loading ASR model: {cfg.asr_model}")
    device_map = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    kwargs = dict(
        dtype=dtype,
        device_map=device_map,
        max_inference_batch_size=1,
        max_new_tokens=1024,
    )
    attn = "flash_attention_2" if torch.cuda.is_available() else "sdpa"
    try:
        model = Qwen3ASRModel.from_pretrained(cfg.asr_model, attn_implementation=attn, **kwargs)
    except Exception as e:
        log(f"ASR {attn} load failed; falling back to PyTorch SDPA: {e}")
        model = Qwen3ASRModel.from_pretrained(cfg.asr_model, attn_implementation="sdpa", **kwargs)

    log("Transcribing source audio...")
    results = model.transcribe(audio=str(audio), language=language if language and language != "Auto" else None)
    r = results[0]
    detected = getattr(r, "language", None) or "Unknown"
    text = getattr(r, "text", str(r)).strip()
    return detected, text


def translate_deepseek(text: str, target_language: str, cfg: PipelineConfig, source_language: str = "Auto", log=print, source_duration_hint: Optional[float] = None) -> str:
    from openai import OpenAI
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set. Set it before launching the UI.")
    client = OpenAI(api_key=api_key, base_url=cfg.deepseek_base_url)
    log(f"Translating to {target_language} with {cfg.deepseek_model}...")

    duration_hint = ""
    if source_duration_hint:
        duration_hint = f"\nThe original speech is approximately {source_duration_hint:.1f} seconds. Keep the translation concise enough to speak naturally in a similar duration."

    prompt = f"""Translate the following transcript from {source_language} to {target_language}.
Keep meaning faithful, conversational, and suitable for spoken dubbing.
Return only the translated speech text.{duration_hint}

Transcript:
{text}"""
    resp = client.chat.completions.create(
        model=cfg.deepseek_model,
        messages=[
            {"role": "system", "content": "You are a professional audiovisual dubbing translator specializing in natural spoken translations."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()


def _check_tts_device(log=print) -> str:
    import torch
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            log(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        return "cuda:0"

    allow_cpu = os.getenv("ALLOW_CPU_TTS", "0").strip().lower() in {"1", "true", "yes", "on"}
    if not allow_cpu:
        raise RuntimeError(
            "CUDA is not available. Qwen TTS is much better on GPU. "
            "Set ALLOW_CPU_TTS=1 to try CPU/Apple-Silicon execution, or deploy this app on a CUDA GPU host."
        )
    log("WARNING: CUDA is not available; ALLOW_CPU_TTS=1 is set. TTS may be very slow on CPU/Apple Silicon.")
    return "cpu"


def synthesize_qwen_clone(text: str, target_language: str, ref_audio: Path, out_wav: Path, cfg: PipelineConfig, log=print) -> None:
    if target_language not in SUPPORTED_TTS_LANGUAGES:
        raise RuntimeError(f"Qwen3-TTS currently supports {sorted(SUPPORTED_TTS_LANGUAGES)}. Selected: {target_language}")

    import torch
    from qwen_tts import Qwen3TTSModel

    device_map = _check_tts_device(log=log)
    dtype = torch.bfloat16 if device_map.startswith("cuda") else torch.float32

    log(f"Loading TTS model: {cfg.tts_model}")
    kwargs = dict(device_map=device_map, dtype=dtype)
    attn = "flash_attention_2" if device_map.startswith("cuda") else "sdpa"
    try:
        model = Qwen3TTSModel.from_pretrained(cfg.tts_model, attn_implementation=attn, **kwargs)
    except Exception as e:
        log(f"TTS {attn} load failed; falling back to PyTorch SDPA: {e}")
        model = Qwen3TTSModel.from_pretrained(cfg.tts_model, attn_implementation="sdpa", **kwargs)

    x_vector_only = os.getenv("QWEN_TTS_X_VECTOR_ONLY", "1").strip().lower() not in {"0", "false", "no", "off"}
    log(f"Creating Vas voice-clone prompt from fixed reference: {ref_audio} (x_vector_only_mode={x_vector_only})")
    # Deliberately omit ref_text by default. Passing source text can leak the source language into cloned speech.
    prompt = model.create_voice_clone_prompt(ref_audio=str(ref_audio), ref_text=None, x_vector_only_mode=x_vector_only)

    max_new_tokens = int(os.getenv("QWEN_TTS_MAX_NEW_TOKENS", "2048") or "2048")
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": True,
        "top_k": int(os.getenv("QWEN_TTS_TOP_K", "50")),
        "top_p": float(os.getenv("QWEN_TTS_TOP_P", "1.0")),
        "temperature": float(os.getenv("QWEN_TTS_TEMPERATURE", "0.9")),
        "repetition_penalty": float(os.getenv("QWEN_TTS_REPETITION_PENALTY", "1.05")),
        "subtalker_dosample": True,
        "subtalker_top_k": int(os.getenv("QWEN_TTS_SUBTALKER_TOP_K", "50")),
        "subtalker_top_p": float(os.getenv("QWEN_TTS_SUBTALKER_TOP_P", "1.0")),
        "subtalker_temperature": float(os.getenv("QWEN_TTS_SUBTALKER_TEMPERATURE", "0.9")),
    }
    log(f"Synthesizing translated speech in Vas's voice: max_new_tokens={max_new_tokens}...")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    wavs, sr = model.generate_voice_clone(text=text, language=target_language, voice_clone_prompt=prompt, **gen_kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    log(f"Qwen TTS generation elapsed: {time.perf_counter() - t0:.2f}s")
    sf.write(str(out_wav), wavs[0], sr)


def timefit_audio(src_wav: Path, target_duration: float, out_wav: Path, log=print) -> dict:
    current = ffprobe_duration(src_wav)
    result = {"raw_duration": current, "target_duration": target_duration, "ratio": 0.0, "warning": None}
    if current <= 0 or target_duration <= 0:
        shutil.copy2(src_wav, out_wav)
        return result

    ratio = current / target_duration
    result["ratio"] = ratio
    if ratio > float(os.getenv("ATEMPO_MAX_THRESHOLD", "1.50")):
        result["warning"] = f"TTS is {ratio:.2f}x the source duration; output may sound rushed."
        log(f"WARNING: {result['warning']}")

    filters = []
    r = ratio
    while r > 2.0:
        filters.append("atempo=2.0")
        r /= 2.0
    while r < 0.5:
        filters.append("atempo=0.5")
        r /= 0.5
    filters.append(f"atempo={r:.6f}")
    log(f"Time-fitting output audio: {current:.2f}s -> {target_duration:.2f}s, ratio={ratio:.3f}")
    run_cmd(["ffmpeg", "-y", "-i", str(src_wav), "-filter:a", ",".join(filters), "-ar", "24000", "-ac", "1", str(out_wav)], log=log)
    return result


def cleanup_cuda(log=print) -> None:
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            log("Cleared CUDA cache.")
    except Exception as e:
        log(f"CUDA cleanup skipped: {e}")


def run_pipeline(input_path: str, target_language: str, source_language: str = "Auto", progress_log: Callable[[str], None] = print) -> dict:
    cfg = PipelineConfig()
    cfg.workdir.mkdir(parents=True, exist_ok=True)
    job = cfg.workdir / (time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    job.mkdir(parents=True)
    log_lines: list[str] = []

    def log(msg: str):
        log_lines.append(str(msg))
        progress_log(str(msg))

    src_input = job / ("input" + Path(input_path).suffix.lower())
    source_wav = job / "source_16k.wav"
    ref_wav = job / "vas_reference_16k.wav"
    raw_tts = job / "vas_dub_raw.wav"
    out_audio = job / "vas_dubbed_audio.wav"
    meta_path = job / "metadata.json"

    started = time.perf_counter()
    timing: dict[str, float] = {}
    try:
        log(f"Job dir: {job}")
        shutil.copy2(input_path, src_input)

        t0 = time.perf_counter()
        src_dur = normalize_input_audio(src_input, source_wav, log=log)
        timing["audio_normalization_s"] = time.perf_counter() - t0

        normalize_reference_audio(cfg.voice_reference, ref_wav, log=log)

        t0 = time.perf_counter()
        detected, transcript = transcribe_qwen(source_wav, source_language, cfg, log=log)
        timing["asr_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        translated = translate_deepseek(transcript, target_language, cfg, detected, log=log, source_duration_hint=src_dur)
        timing["translation_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        synthesize_qwen_clone(translated, target_language, ref_wav, raw_tts, cfg, log=log)
        timing["tts_s"] = time.perf_counter() - t0

        timefit_metrics = timefit_audio(raw_tts, src_dur, out_audio, log=log)
        cleanup_cuda(log=log)

        elapsed = time.perf_counter() - started
        timing["total_s"] = elapsed
        meta = {
            "status": "ok",
            "job_dir": str(job),
            "source_duration_s": src_dur,
            "target_language": target_language,
            "detected_language": detected,
            "transcript": transcript,
            "translated_text": translated,
            "output_audio": str(out_audio),
            "voice_reference": str(cfg.voice_reference),
            "elapsed_s": elapsed,
            "timing": timing,
            "tts_raw_duration_s": timefit_metrics.get("raw_duration"),
            "tts_fit_ratio": timefit_metrics.get("ratio"),
            "tts_warning": timefit_metrics.get("warning"),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        (job / "run.log").write_text("\n".join(log_lines))
        return meta
    except Exception as e:
        meta = {"status": "error", "job_dir": str(job), "error": str(e), "log": log_lines}
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        (job / "run.log").write_text("\n".join(log_lines))
        raise
