#!/usr/bin/env python3
"""TTS Benchmark - Compare attention implementations for Qwen TTS."""

import time
import os
import torch
from qwen_tts import Qwen3TTSModel

# Test text in Chinese
TEST_TEXT = "这是一个简短的测试句子，用于测试语音合成的速度。"


def benchmark_tts(attn_impl, ref_audio_path):
    """Benchmark TTS with given attention implementation."""
    print(f"\n=== Testing with attn_implementation={attn_impl} ===")

    # Clear cache before loading
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tts_model = os.getenv("QWEN_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    kwargs = dict(device_map="cuda:0", dtype=torch.bfloat16)

    load_start = time.perf_counter()
    try:
        model = Qwen3TTSModel.from_pretrained(tts_model, attn_implementation=attn_impl, **kwargs)
        load_time = time.perf_counter() - load_start
        print(f"Model load time: {load_time:.2f}s")
    except Exception as e:
        print(f"Failed to load with {attn_impl}: {e}")
        return None

    # Create a simple voice clone prompt (x-vector only mode)
    prompt = model.create_voice_clone_prompt(
        ref_audio=ref_audio_path,
        ref_text="placeholder",
        x_vector_only_mode=True
    )

    # Warmup
    print("Warmup run...")
    _ = model.generate_voice_clone(text="测试。", language="Chinese", voice_clone_prompt=prompt, max_new_tokens=256)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Benchmark
    print(f"Generating: {TEST_TEXT}")
    gen_start = time.perf_counter()
    wavs, sr = model.generate_voice_clone(
        text=TEST_TEXT,
        language="Chinese",
        voice_clone_prompt=prompt,
        max_new_tokens=512,
        do_sample=True,
        top_k=50,
        top_p=1.0,
        temperature=0.9,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    gen_time = time.perf_counter() - gen_start

    audio_duration = len(wavs[0]) / sr
    rtf = gen_time / audio_duration if audio_duration > 0 else float("inf")

    print(f"Generation time: {gen_time:.2f}s")
    print(f"Audio duration: {audio_duration:.2f}s")
    print(f"Real-time factor (RTF): {rtf:.3f} (lower is faster)")

    # Cleanup
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "attn_impl": attn_impl,
        "load_time": load_time,
        "gen_time": gen_time,
        "audio_duration": audio_duration,
        "rtf": rtf,
    }


if __name__ == "__main__":
    import sys

    print("TTS Benchmark - Comparing attention implementations")
    print(f"PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"GPU: {gpu_name}")

    # Reference audio path
    ref_audio = sys.argv[1] if len(sys.argv) > 1 else "/app/runs/20260603-114531-d78caa76/reference_15s.wav"
    print(f"Reference audio: {ref_audio}")

    results = []

    # Test FlashAttention2
    r1 = benchmark_tts("flash_attention_2", ref_audio)
    if r1:
        results.append(r1)

    # Test SDPA
    r2 = benchmark_tts("sdpa", ref_audio)
    if r2:
        results.append(r2)

    print("\n=== Summary ===")
    for r in results:
        impl = r["attn_impl"]
        gen = r["gen_time"]
        rtf = r["rtf"]
        print(f"{impl}: gen={gen:.2f}s, RTF={rtf:.3f}")

    if len(results) == 2:
        speedup = results[1]["gen_time"] / results[0]["gen_time"]
        print(f"\nFlashAttention2 speedup: {speedup:.2f}x")
