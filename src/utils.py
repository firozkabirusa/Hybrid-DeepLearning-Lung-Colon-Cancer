"""
Utility helpers.

Author: Md Firoz Kabir
"""

import json
import matplotlib.pyplot as plt


def plot_history(history_json: str, out_path: str):
    with open(history_json) as f:
        history = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history["loss"], label="train")
    axes[0].plot(history["val_loss"], label="val")
    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()

    axes[1].plot(history["accuracy"], label="train")
    axes[1].plot(history["val_accuracy"], label="val")
    axes[1].set_title("Training and Validation Accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
