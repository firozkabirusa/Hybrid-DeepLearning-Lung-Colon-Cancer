"""
Feature reduction stage of the hybrid pipeline.

Two complementary methods:
  1. PCA   — linear projection retaining 95% of variance.
  2. Convolutional autoencoder — non-linear compression.

Reduction is applied AFTER the dual-CNN feature extractor and BEFORE
the dense classifier, mitigating the curse of dimensionality on
high-resolution histopathological inputs.

Author: Md Firoz Kabir
"""

import numpy as np
from sklearn.decomposition import PCA

from tensorflow.keras import layers, Model, Input


def fit_pca(features: np.ndarray, variance: float = 0.95) -> PCA:
    pca = PCA(n_components=variance, svd_solver="full")
    pca.fit(features)
    return pca


def build_conv_autoencoder(input_shape=(224, 224, 3), latent_dim: int = 256) -> Model:
    inputs = Input(shape=input_shape)

    x = layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D(2)(x)
    shape_before_flatten = x.shape[1:]
    x = layers.Flatten()(x)
    latent = layers.Dense(latent_dim, activation="relu", name="latent")(x)

    x = layers.Dense(int(np.prod(shape_before_flatten)), activation="relu")(latent)
    x = layers.Reshape(shape_before_flatten)(x)
    x = layers.UpSampling2D(2)(x)
    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.UpSampling2D(2)(x)
    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.UpSampling2D(2)(x)
    outputs = layers.Conv2D(input_shape[-1], 3, activation="sigmoid", padding="same")(x)

    autoencoder = Model(inputs, outputs, name="ConvAutoencoder")
    encoder = Model(inputs, latent, name="Encoder")
    return autoencoder, encoder
