"""M0 (dense baseline), M0c (capacity control) and M1 (convolutional) autoencoders.

All models reconstruct a (5 frames x 128 Mel) patch. M0 is the published DCASE
2026 Task 2 dense baseline ported to Keras (see equiv_check in the source
repository); M1 replaces the dense stack with depthwise-separable convolution.
"""

from __future__ import annotations

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

PATCH_SHAPE = (5, 128, 1)
LATENT_SIZE = 8


def dense_block(x, width):
    x = layers.Dense(width)(x)
    x = layers.BatchNormalization(momentum=0.99, epsilon=1e-3)(x)
    return layers.ReLU()(x)


def dense_autoencoder(name: str, widths: tuple[int, ...]) -> keras.Model:
    inputs = keras.Input(shape=PATCH_SHAPE)
    x = layers.Flatten()(inputs)
    for width in widths:
        x = dense_block(x, width)
    x = dense_block(x, LATENT_SIZE)
    for width in reversed(widths):
        x = dense_block(x, width)
    outputs = layers.Reshape(PATCH_SHAPE)(layers.Dense(640)(x))
    return keras.Model(inputs, outputs, name=name)


def build_m0() -> keras.Model:
    """Published DCASE 2026 dense baseline: 4x128 encoder, 8-unit latent."""
    return dense_autoencoder("M0", (128, 128, 128, 128))


def build_m0c() -> keras.Model:
    """Dense control matched to M1's parameter count within 5%."""
    return dense_autoencoder("M0c", (34,))


def build_m1(channels: int = 16, blocks: int = 2, latent: int = LATENT_SIZE,
             name: str = "M1") -> keras.Model:
    """Depthwise-separable convolutional autoencoder on (5, 128, 1) patches."""
    inputs = keras.Input(shape=PATCH_SHAPE)
    x = inputs
    for _ in range(blocks):
        x = layers.SeparableConv2D(channels, 3, strides=(1, 2), padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(latent, name="bottleneck")(x)
    x = layers.Dense(5 * 32 * channels, activation="relu")(x)
    x = layers.Reshape((5, 32, channels))(x)
    for _ in range(blocks):
        x = layers.UpSampling2D(size=(1, 2), interpolation="nearest")(x)
        x = layers.SeparableConv2D(channels, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    outputs = layers.Conv2D(1, 1, name="reconstruction")(x)
    return keras.Model(inputs, outputs, name=name)


BUILDERS = {"M0": build_m0, "M0c": build_m0c, "M1": build_m1}


def param_counts(model: keras.Model) -> dict:
    """Trainable (PyTorch-comparable) and total (Keras) parameter counts."""
    trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    return {"trainable": trainable, "total": int(model.count_params())}


def macs_per_patch(model: keras.Model) -> int:
    """Analytic multiply-accumulate count for one (5, 128, 1) patch."""
    total = 0
    for layer in model.layers:
        cfg = layer.get_config()
        if isinstance(layer, layers.SeparableConv2D):
            _, h, w, c_in = layer.input.shape
            _, oh, ow, c_out = layer.output.shape
            k = cfg["kernel_size"][0]
            total += int(oh * ow * c_in * k * k)            # depthwise, at output stride
            total += int(oh * ow * c_in * c_out)            # pointwise
        elif isinstance(layer, layers.Conv2D) and layer.name != "reconstruction":
            _, h, w, c_in = layer.input.shape
            _, oh, ow, c_out = layer.output.shape
            k = cfg["kernel_size"][0]
            total += int(oh * ow * c_in * c_out * k * k)
        elif isinstance(layer, layers.Conv2D):              # 1x1 reconstruction head
            _, h, w, c_in = layer.input.shape
            total += int(h * w * c_in)
        elif isinstance(layer, layers.Dense):
            _, din = layer.input.shape
            total += int(din * layer.output.shape[-1])
        elif isinstance(layer, layers.Flatten) or isinstance(layer, layers.Reshape):
            continue
    return total
