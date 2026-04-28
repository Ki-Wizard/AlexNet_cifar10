"""AlexNet-style models for CIFAR-10 overfitting experiments."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers


INPUT_SHAPE = (32, 32, 3)
NUM_CLASSES = 10


def build_baseline_alexnet(input_shape: tuple[int, int, int] = INPUT_SHAPE) -> keras.Model:
    """Build a compact AlexNet-style baseline for CIFAR-10.

    The model keeps the original AlexNet idea of 5 convolution layers followed
    by 3 dense layers, but scales the filter and dense sizes for 32x32 images.
    It intentionally avoids augmentation, batch normalization, and strong
    regularization so that overfitting can be observed.
    """

    inputs = keras.Input(shape=input_shape)

    x = layers.Conv2D(64, kernel_size=3, padding="same", activation="relu")(inputs)
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = layers.Conv2D(192, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = layers.Conv2D(384, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.Conv2D(256, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.Conv2D(256, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(1024, activation="relu")(x)
    x = layers.Dense(512, activation="relu")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    return keras.Model(inputs, outputs, name="baseline_alexnet_cifar10")


def build_improved_alexnet(
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
    weight_decay: float = 1e-4,
    dropout_rate: float = 0.5,
) -> keras.Model:
    """Build an improved AlexNet-style model with regularization.

    Improvements applied:
    - external data augmentation in train.py
    - batch normalization after major convolution/dense layers
    - L2 weight decay
    - dropout in the classifier
    """

    l2 = regularizers.l2(weight_decay)

    inputs = keras.Input(shape=input_shape)
    x = inputs

    x = _conv_bn_relu(x, 64, kernel_size=3, weight_decay=weight_decay)
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = _conv_bn_relu(x, 192, kernel_size=3, weight_decay=weight_decay)
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = _conv_bn_relu(x, 384, kernel_size=3, weight_decay=weight_decay)
    x = _conv_bn_relu(x, 256, kernel_size=3, weight_decay=weight_decay)
    x = _conv_bn_relu(x, 256, kernel_size=3, weight_decay=weight_decay)
    x = layers.MaxPooling2D(pool_size=2)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(1024, kernel_regularizer=l2, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout_rate)(x)

    x = layers.Dense(512, kernel_regularizer=l2, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout_rate)(x)

    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    return keras.Model(inputs, outputs, name="improved_alexnet_cifar10")


def _conv_bn_relu(
    x: tf.Tensor,
    filters: int,
    kernel_size: int,
    weight_decay: float,
) -> tf.Tensor:
    x = layers.Conv2D(
        filters,
        kernel_size=kernel_size,
        padding="same",
        kernel_regularizer=regularizers.l2(weight_decay),
        use_bias=False,
    )(x)
    x = layers.BatchNormalization()(x)
    return layers.Activation("relu")(x)
