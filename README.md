# Advancing Cancer Classification with Hybrid Deep Learning: Lung and Colon Cancer Detection

**Author:** Md Firoz Kabir
**Affiliation:** Master's in Information Technology, University of the Cumberlands, USA
**Contact:** firozkabirusa@gmail.com

---

## Abstract

A hybrid deep learning framework for classifying high-dimensional histopathological images into **five lung and colon tissue categories**:

1. Colon Adenocarcinoma
2. Colon Benign Tissue
3. Lung Adenocarcinoma
4. Lung Benign Tissue
5. Lung Squamous Cell Carcinoma

The model uses a **dual-CNN feature extractor** (3×3 + 5×5 convolution branches) followed by **PCA-based feature reduction**, **global average pooling**, dense layers with dropout, and a softmax classifier. The pipeline mitigates the curse of dimensionality on 224×224×3 inputs and achieves **99% test accuracy**.

---

## Dataset

| Property | Value |
|---|---|
| Total images | 20,000 |
| Classes | 5 |
| Test images | 2,500 (500 per class) |
| Image size | 224 × 224 × 3 |
| File format | JPEG |

---

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── LICENSE
├── src/
│   ├── data_loader.py
│   ├── augment.py
│   ├── normalize.py
│   ├── feature_reduction.py      # PCA + autoencoder
│   ├── models.py                 # dual-CNN hybrid architecture
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
├── results/
│   ├── classification_report.txt
│   ├── metrics.json
│   └── confusion_matrix.txt
└── docs/
    └── methodology.md
```

---

## Results

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Colon Adenocarcinoma | 1.00 | 1.00 | 1.00 | 500 |
| Colon Benign Tissue | 1.00 | 1.00 | 1.00 | 500 |
| Lung Adenocarcinoma | 0.98 | 0.98 | 0.98 | 500 |
| Lung Benign Tissue | 1.00 | 1.00 | 1.00 | 500 |
| Lung Squamous Cell Carcinoma | 0.98 | 0.97 | 0.98 | 500 |
| **Accuracy** | | | **0.99** | 2500 |
| Macro Avg | 0.99 | 0.99 | 0.99 | 2500 |
| Weighted Avg | 0.99 | 0.99 | 0.99 | 2500 |

### Confusion Matrix

```
                            Pred:CA  Pred:CB  Pred:LA  Pred:LB  Pred:LS
Colon Adenocarcinoma           499        1        0        0        0
Colon Benign Tissue              1      499        0        0        0
Lung  Adenocarcinoma             0        0      491        0        9
Lung  Benign Tissue              0        0        0      500        0
Lung  Squamous Cell Carcinoma    0        0       14        0      486
```

---

## Installation

```bash
git clone https://github.com/firozkabirusa/Hybrid-DeepLearning-Lung-Colon-Cancer.git
cd Hybrid-DeepLearning-Lung-Colon-Cancer
pip install -r requirements.txt
```

## Usage

```bash
python src/train.py --epochs 25 --batch_size 32
python src/evaluate.py --weights checkpoints/best.h5 --test_dir data/test
```

---

## Citation

```bibtex
@article{kabir2024lungcolon,
  title  = {Advancing Cancer Classification with Hybrid Deep Learning: Image Analysis for Lung and Colon Cancer Detection},
  author = {Kabir, Md Firoz},
  year   = {2024}
}
```

## License

MIT License — see [LICENSE](LICENSE).
