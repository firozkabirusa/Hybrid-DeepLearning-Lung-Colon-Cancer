"""
Hybrid dual-CNN architecture for lung and colon cancer classification.

  cnn_model_1  — 3x3 filters, fine-grained features
  cnn_model_2  — 5x5 filters, global / contextual features

Both branches feed into Global Average Pooling, are concatenated, then
passed through dense layers with dropout regularisation, ending in a
softmax over five tissue classes.

Author: Md Firoz Kabir
"""

from tensorflow.keras import layers, Model, Input

NUM_CLASSES = 5
IMG_SHAPE = (224, 224, 3)


def _conv_block(x, filters: int, kernel_size: int):
    x = layers.Conv2D(filters, kernel_size, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    return layers.MaxPooling2D(2)(x)


def build_cnn_branch_3x3(inputs):
    x = _conv_block(inputs, 32, 3)
    x = _conv_block(x, 64, 3)
    x = _conv_block(x, 128, 3)
    return x


def build_cnn_branch_5x5(inputs):
    x = _conv_block(inputs, 32, 5)
    x = _conv_block(x, 64, 5)
    x = _conv_block(x, 128, 5)
    return x


def build_hybrid_dual_cnn(num_classes: int = NUM_CLASSES,
                          dropout: float = 0.4) -> Model:
    inputs = Input(shape=IMG_SHAPE)

    f1 = build_cnn_branch_3x3(inputs)
    f2 = build_cnn_branch_5x5(inputs)

    p1 = layers.GlobalAveragePooling2D()(f1)
    p2 = layers.GlobalAveragePooling2D()(f2)

    merged = layers.Concatenate()([p1, p2])

    x = layers.Dense(256, activation="relu")(merged)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout / 2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return Model(inputs, outputs, name="Hybrid_DualCNN_LungColon")
