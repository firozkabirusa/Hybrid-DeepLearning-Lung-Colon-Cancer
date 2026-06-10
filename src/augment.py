"""
Offline augmentation using Augmentor library.

Used to expand the original 1,750 source images into 20,000 augmented
training samples (5 classes × 4,000) before normalisation.

Augmentations:
  - rotation, translation, scaling, flipping, shearing
  - brightness and contrast adjustment

Author: Md Firoz Kabir
"""

import os
import Augmentor


def augment_directory(class_dir: str, target_count: int = 4000) -> None:
    pipeline = Augmentor.Pipeline(class_dir)
    pipeline.rotate(probability=0.7, max_left_rotation=15, max_right_rotation=15)
    pipeline.zoom(probability=0.5, min_factor=0.9, max_factor=1.1)
    pipeline.flip_left_right(probability=0.5)
    pipeline.flip_top_bottom(probability=0.3)
    pipeline.shear(probability=0.3, max_shear_left=10, max_shear_right=10)
    pipeline.random_brightness(probability=0.5, min_factor=0.85, max_factor=1.15)
    pipeline.random_contrast(probability=0.5, min_factor=0.85, max_factor=1.15)
    pipeline.sample(target_count)


if __name__ == "__main__":
    import sys
    augment_directory(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4000)
