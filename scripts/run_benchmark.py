#!/usr/bin/env python3
"""Benchmark runner for the audio-only Vas Voice Dubber.

Usage:
    python scripts/run_benchmark.py --input /path/to/audio.wav --target Chinese

Outputs benchmark results to stdout as JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from pipeline import ffprobe_duration, run_pipeline


def main():
    parser = argparse.ArgumentParser(description="Run audio-only dubbing benchmark")
    parser.add_argument("--input", required=True, help="Input audio/video path")
    parser.add_argument("--target", default="Chinese", help="Target language")
    parser.add_argument("--source", default="Auto", help="Source language")
    parser.add_argument("--output-json", help="Write results to JSON file")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    print("=== Vas Voice Dubber Benchmark ===", file=sys.stderr)
    print(f"Input: {args.input}", file=sys.stderr)
    print(f"Direction: {args.source} -> {args.target}", file=sys.stderr)

    input_duration = ffprobe_duration(args.input)
    print(f"Input duration: {input_duration:.2f}s", file=sys.stderr)

    start = time.perf_counter()
    result = run_pipeline(
        input_path=args.input,
        target_language=args.target,
        source_language=args.source,
    )
    wall_time = time.perf_counter() - start

    result["benchmark"] = {
        "input_path": args.input,
        "input_duration_s": input_duration,
        "wall_time_s": wall_time,
        "realtime_factor": wall_time / input_duration if input_duration > 0 else None,
    }

    if result.get("output_audio") and os.path.exists(result["output_audio"]):
        out_path = result["output_audio"]
        out_duration = ffprobe_duration(out_path)
        out_size = os.path.getsize(out_path)
        result["output"] = {
            "path": out_path,
            "duration_s": out_duration,
            "size_bytes": out_size,
            "size_mb": out_size / (1024 * 1024),
        }

    print("\n=== Benchmark Results ===", file=sys.stderr)
    print(f"Status: {result.get('status')}", file=sys.stderr)
    print(f"Total time: {wall_time:.2f}s", file=sys.stderr)
    if result["benchmark"]["realtime_factor"] is not None:
        print(f"Realtime factor: {result['benchmark']['realtime_factor']:.2f}x", file=sys.stderr)
    if result.get("timing"):
        t = result["timing"]
        print(f"  Audio normalization: {t.get('audio_normalization_s', 0):.2f}s", file=sys.stderr)
        print(f"  ASR: {t.get('asr_s', 0):.2f}s", file=sys.stderr)
        print(f"  Translation: {t.get('translation_s', 0):.2f}s", file=sys.stderr)
        print(f"  TTS: {t.get('tts_s', 0):.2f}s", file=sys.stderr)
    if result.get("tts_fit_ratio"):
        print(f"TTS fit ratio: {result['tts_fit_ratio']:.2f}x", file=sys.stderr)
    if result.get("output"):
        o = result["output"]
        print(f"Output: {o['path']} ({o['duration_s']:.2f}s, {o['size_mb']:.2f} MB)", file=sys.stderr)

    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"Results written to: {args.output_json}", file=sys.stderr)


if __name__ == "__main__":
    main()
