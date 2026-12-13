"""CPU latency and memory benchmarks for FP32/quantized flatbuffers."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import tensorflow as tf

from .audio import load_near_channel
from .features import log_mel, scaled_patches
from .metrics import clip_score


def _interpreter(blob: bytes, threads: int = 1):
    engine = tf.lite.Interpreter(model_content=blob, num_threads=threads)
    engine.allocate_tensors()
    return engine


def _quantizer(engine):
    inp, out = engine.get_input_details()[0], engine.get_output_details()[0]
    integer = inp["dtype"] == np.int8
    return inp, out, integer


def invoke_ms(blob: bytes, patch: np.ndarray, *, sessions: int = 5,
              calls: int = 200, warmup: int = 50) -> dict:
    """Time single-patch invocations across fresh interpreters."""
    all_times = []
    load_times = []
    for _ in range(sessions):
        start = time.perf_counter()
        engine = _interpreter(blob)
        load_times.append((time.perf_counter() - start) * 1000)
        inp, out, integer = _quantizer(engine)
        scale, zero = inp["quantization"]
        payload = patch if patch.ndim == 4 else patch[None, ..., None]
        if integer:
            payload = np.clip(np.rint(payload / scale + zero), -128, 127).astype(np.int8)
        for _ in range(warmup):
            engine.set_tensor(inp["index"], payload)
            engine.invoke()
        for _ in range(calls):
            t0 = time.perf_counter()
            engine.set_tensor(inp["index"], payload)
            engine.invoke()
            all_times.append((time.perf_counter() - t0) * 1000)
        del engine
        gc.collect()
    times = np.asarray(all_times)
    return {
        "median_ms": float(np.median(times)),
        "mean_ms": float(times.mean()),
        "q1_ms": float(np.percentile(times, 25)),
        "q3_ms": float(np.percentile(times, 75)),
        "iqr_ms": float(np.percentile(times, 75) - np.percentile(times, 25)),
        "p95_ms": float(np.percentile(times, 95)),
        "n_calls": int(times.size),
        "sessions": sessions,
        "session_load_median_ms": float(np.median(load_times)),
        "times": times,
    }


def reconstruct_clip(blob: bytes, wav: Path, scaler: Path, engine=None) -> float:
    samples, sr = load_near_channel(wav)
    patches = scaled_patches(log_mel(samples, sr), scaler)
    engine = engine or _interpreter(blob)
    inp, out, integer = _quantizer(engine)
    scale, zero = inp["quantization"]
    out_scale, out_zero = out["quantization"]
    recon = np.empty_like(patches)
    for i, patch in enumerate(patches):
        payload = patch[None, ..., None] if patch.ndim == 2 else patch[None]
        if integer:
            payload = np.clip(np.rint(payload / scale + zero), -128, 127).astype(np.int8)
        engine.set_tensor(inp["index"], payload)
        engine.invoke()
        value = engine.get_tensor(out["index"])[0]
        if integer:
            value = (value.astype(np.float32) - out_zero) * out_scale
        if value.ndim == 3 and value.shape[-1] == 1:
            value = value[..., 0]
        recon[i] = value
    return clip_score(patches, recon)


def end_to_end_ms(blob: bytes, wavs: list[Path], scaler: Path, *, repeats: int = 1) -> dict:
    engine = _interpreter(blob)
    for wav in wavs[:2]:  # warm up caches
        reconstruct_clip(blob, wav, scaler, engine)
    times = []
    for _ in range(repeats):
        for wav in wavs:
            t0 = time.perf_counter()
            reconstruct_clip(blob, wav, scaler, engine)
            times.append((time.perf_counter() - t0) * 1000)
    arr = np.asarray(times)
    return {"median_ms": float(np.median(arr)), "iqr_ms": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
            "p95_ms": float(np.percentile(arr, 95)), "n_clips": int(arr.size)}


def peak_rss_mb(blob: bytes, patch: np.ndarray, calls: int = 300) -> dict:
    gc.collect()
    process = psutil.Process()
    before = process.memory_info().rss
    engine = _interpreter(blob)
    inp, out, integer = _quantizer(engine)
    scale, zero = inp["quantization"]
    payload = patch if patch.ndim == 4 else patch[None, ..., None]
    if integer:
        payload = np.clip(np.rint(payload / scale + zero), -128, 127).astype(np.int8)
    for _ in range(calls):
        engine.set_tensor(inp["index"], payload)
        engine.invoke()
    after = process.memory_info().rss
    peak = getattr(process.memory_info(), "peak_wset", None)
    return {"rss_delta_mb": (after - before) / 2**20,
            "peak_wset_mb": (peak / 2**20) if peak else None}
