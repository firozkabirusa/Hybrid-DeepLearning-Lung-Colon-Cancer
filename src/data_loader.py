"""
Histopathological image loader for lung and colon cancer classification.

Author: Md Firoz Kabir
"""

import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

CLASS_NAMES = [
    "Colon_Adenocarcinoma",
    "Colon_Benign_Tissue",
    "Lung_Adenocarcinoma",
    "Lung_Benign_Tissue",
    "Lung_Squamous_Cell_Carcinoma",
]
IMG_SIZE = (224, 224)


def build_train_generator(train_dir: str, batch_size: int = 32, val_split: float = 0.15):
    datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        shear_range=0.1,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=(0.85, 1.15),
        validation_split=val_split,
    )
    train_gen = datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        classes=CLASS_NAMES,
        subset="training",
        shuffle=True,
    )
    val_gen = datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        classes=CLASS_NAMES,
        subset="validation",
        shuffle=False,
    )
    return train_gen, val_gen


def build_test_generator(test_dir: str, batch_size: int = 32):
    datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    return datagen.flow_from_directory(
        test_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        classes=CLASS_NAMES,
        shuffle=False,
    )
