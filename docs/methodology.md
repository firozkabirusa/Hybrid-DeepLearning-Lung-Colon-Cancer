# Methodology

**Author:** Md Firoz Kabir

## 1. Dataset

- 20,000 histopathological images expanded from 1,750 originals via Augmentor.
- Five classes: Colon Adenocarcinoma, Colon Benign Tissue, Lung Adenocarcinoma, Lung Benign Tissue, Lung Squamous Cell Carcinoma.
- Balanced: 4,000 images per class for training and validation; 500 per class for testing (2,500 total test images).
- Image resolution: 512×512 (resized to 224×224 for the network input).

## 2. Preprocessing

| Step | Detail |
|---|---|
| Resize | 224 × 224 |
| Normalisation | Min-max → [0, 1] (Z-score and decimal scaling also implemented) |
| Augmentation | rotation, translation, scaling, flipping, shearing, brightness/contrast jitter |

## 3. Feature Reduction

Two complementary techniques used to mitigate the curse of dimensionality on 224 × 224 × 3 inputs:

- **PCA** retaining 95% of variance from the post-convolutional feature vector.
- **Convolutional autoencoder** with 256-dim latent code.

## 4. Hybrid Architecture (dual CNN)

```
Input (224, 224, 3)
   ├── Branch 1: Conv3x3 → BN → MaxPool   (×3 blocks: 32, 64, 128 filters)
   └── Branch 2: Conv5x5 → BN → MaxPool   (×3 blocks: 32, 64, 128 filters)
        │
        ├── GlobalAveragePooling (branch 1)
        ├── GlobalAveragePooling (branch 2)
        │
        ├── Concatenate
        ├── Dense(256, ReLU) + Dropout(0.4)
        ├── Dense(128, ReLU) + Dropout(0.2)
        └── Dense(5, Softmax)
```

The 3×3 branch captures fine-grained textural detail; the 5×5 branch captures larger contextual patterns.

## 5. Training Configuration

| Parameter | Value |
|---|---|
| Loss | categorical cross-entropy |
| Optimiser | Adam, learning rate 1e-4 |
| Batch size | 32 |
| Max epochs | 25 (early stopping, patience 6) |
| Validation split | 15% |

## 6. Result

- Overall accuracy: **0.99** on 2,500 held-out test images.
- Macro and weighted F1: **0.99**.
- Misclassifications confined almost entirely to Lung Adenocarcinoma ↔ Lung Squamous Cell Carcinoma (a clinically well-known difficult differential).
