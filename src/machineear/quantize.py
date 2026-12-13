"""Export TensorFlow Lite flatbuffers: FP32, FP16, dynamic-range INT8, full INT8."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from .models import PATCH_SHAPE

MODES = ("fp32", "fp16", "dynamic", "int8")


def _concrete(model):
    @tf.function(input_signature=[tf.TensorSpec((1, *PATCH_SHAPE), tf.float32, name="patch")],
                 autograph=False)
    def infer(patch):
        return model(patch, training=False)

    return infer.get_concrete_function()


def export(model, calibration: np.ndarray, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    concrete = _concrete(model)

    fp32 = tf.lite.TFLiteConverter.from_concrete_functions([concrete]).convert()

    fp16_conv = tf.lite.TFLiteConverter.from_concrete_functions([concrete])
    fp16_conv.optimizations = [tf.lite.Optimize.DEFAULT]
    fp16_conv.target_spec.supported_types = [tf.float16]
    fp16 = fp16_conv.convert()

    dynamic_conv = tf.lite.TFLiteConverter.from_concrete_functions([concrete])
    dynamic_conv.optimizations = [tf.lite.Optimize.DEFAULT]
    dynamic = dynamic_conv.convert()

    def representative_data():
        for patch in calibration:
            yield [np.asarray(patch, dtype=np.float32)[None, ..., None]]

    int8_conv = tf.lite.TFLiteConverter.from_concrete_functions([concrete])
    int8_conv.optimizations = [tf.lite.Optimize.DEFAULT]
    int8_conv.representative_dataset = representative_data
    int8_conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    int8_conv.inference_input_type = tf.int8
    int8_conv.inference_output_type = tf.int8
    int8 = int8_conv.convert()

    contents = {"fp32": fp32, "fp16": fp16, "dynamic": dynamic, "int8": int8}
    sizes = {}
    for mode, blob in contents.items():
        (out_dir / f"{mode}.tflite").write_bytes(blob)
        sizes[mode] = len(blob)
    weight_bytes = int(sum(np.prod(w.shape) for w in model.trainable_weights) * 4)
    sizes["checkpoint_fp32_weight_bytes"] = weight_bytes
    sizes["params_trainable"] = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    (out_dir / "sizes.json").write_text(json.dumps(sizes, indent=2))
    (out_dir / "calibration.npy").write_bytes(np.asarray(calibration, dtype=np.float32).tobytes())
    return sizes


def load(path: Path) -> bytes:
    return path.read_bytes()
