# Tuberculosis Detection Using Chest X-Ray Images

A deep learning-based approach for classifying chest X-ray images into normal and abnormal categories using image preprocessing, lung segmentation, and transfer learning.

## Overview

This project explores the application of deep learning techniques for tuberculosis-related chest X-ray classification using the **Montgomery County Chest X-ray Dataset**.

The pipeline incorporates lung segmentation masks to isolate relevant lung regions, image preprocessing to standardize inputs, and transfer learning to extract visual features for binary classification.

It also investigates the impact of different optimizers and learning rates on model performance.

## Features

- Chest X-ray image preprocessing and normalization
- Lung region extraction using segmentation masks
- Image resizing and padding to standard dimensions
- Transfer learning with pretrained feature extraction
- Binary classification of normal and abnormal images
- Comparison of multiple optimizers and learning rates
- Early stopping and class weighting
- Evaluation using multiple classification metrics

## Dataset

**Montgomery County Chest X-ray Dataset**

The dataset contains chest radiographs and corresponding lung segmentation masks.

The classification labels used in the current implementation are:

| Label | Class |
|---|---|
| 0 | Normal |
| 1 | Abnormal |

The dataset's abnormal category is used as the positive class in the classification pipeline. An abnormal radiograph should not automatically be interpreted as a confirmed TB diagnosis.

## Methodology

The project follows the workflow below:

1. **Data Loading:** Load chest X-ray images and corresponding lung masks.
2. **Image Preprocessing:** Convert images to grayscale and normalize pixel values.
3. **Lung Segmentation:** Apply binary masks to retain the lung regions.
4. **Image Standardization:** Resize images to 224 × 224 while preserving aspect ratio, followed by center padding.
5. **Dataset Splitting:** Divide the data into training, validation, and testing subsets using stratified sampling.
6. **Feature Extraction:** Extract visual features using a pretrained convolutional neural network.
7. **Classification:** Train a binary classification head to distinguish between the two classes.
8. **Hyperparameter Experiments:** Compare different optimizers and learning rates.
9. **Model Selection:** Select the best configuration based on validation loss.
10. **Evaluation:** Evaluate the selected model on the held-out test set.

## Model Architecture

The current implementation uses transfer learning with a pretrained convolutional neural network.

The architecture consists of:

- Pretrained feature extraction backbone with ImageNet weights
- Frozen pretrained layers
- Global Average Pooling
- Dropout layer (0.4)
- Fully connected output layer
- Sigmoid activation for binary classification

**Transfer Learning Strategy:** Feature extraction. The pretrained backbone remains frozen while the newly added classification head is trained on the target dataset.

## Training Configuration

| Parameter | Value |
|---|---|
| Input Image Size | 224 × 224 |
| Input Channels | 3 |
| Batch Size | 8 |
| Maximum Epochs | 20 |
| Early Stopping Patience | 3 |
| Dropout Rate | 0.4 |
| Loss Function | Binary Cross-Entropy |
| Output Activation | Sigmoid |
| Class Weighting | Balanced |
| Dataset Split | 70% Training / 10% Validation / 20% Testing |

### Optimizer Comparison

The training pipeline evaluates three optimizers across two learning rates.

| Optimizer | Learning Rates |
|---|---|
| Adam | 0.0001, 0.001 |
| SGD | 0.0001, 0.001 |
| RMSprop | 0.0001, 0.001 |

A total of six experimental configurations are compared.

Early stopping monitors validation loss and restores the weights from the best-performing epoch.

## Evaluation Metrics

The selected model is evaluated using:

- **Accuracy:** Overall classification correctness.
- **Precision:** Reliability of positive predictions.
- **Recall (Sensitivity):** Ability to identify actual positive samples.
- **F1-Score:** Harmonic mean of precision and recall.
- **Confusion Matrix:** Distribution of correct and incorrect predictions.
- **ROC-AUC:** Ability to distinguish between the two classes across classification thresholds.

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd TB-Detection
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

### Dependencies

- Python
- TensorFlow
- NumPy
- Pandas
- Matplotlib
- Pillow
- Scikit-learn

## Usage

1. Download and organize the Montgomery County dataset.
2. Place the chest X-ray images in the `img` directory.
3. Place the corresponding segmentation masks in the `mask` directory.
4. Update the dataset and output directory paths in `validation.py`.
5. Run the training script:

```bash
python validation.py
```

The script performs preprocessing, dataset splitting, optimizer experiments, model selection, and final evaluation.

## Outputs

The pipeline generates the following outputs:

| Output | Description |
|---|---|
| `densenet121_tb_best_experiment.keras` | Best selected experimental model |
| `optimizer_comparison.csv` | Comparison of optimizer configurations |
| `tb_optimizer_experiments/` | Individual experiment checkpoints |

Evaluation metrics are displayed after the final testing stage.

## Future Work

Potential extensions to the project include:

- Fine-tuning selected pretrained layers
- Experimenting with additional architectures
- Applying data augmentation techniques
- Exploring further hyperparameter optimization
- Integrating explainability techniques such as Grad-CAM
- Evaluating performance on larger, independent datasets
- Improving model generalization and robustness

## Limitations

- The dataset is relatively small, which may affect generalization.
- Abnormal chest X-rays do not necessarily represent confirmed TB cases.
- Model performance may vary depending on the data split.
- The current implementation uses frozen feature extraction rather than fine-tuning.
- Independent validation on larger and more diverse datasets is necessary.

## Disclaimer

This project is developed for academic and research purposes. It is an experimental image classification system and is not intended to replace professional medical evaluation or serve as a clinically validated diagnostic tool.

## Project Status

**Status:** Research and experimental development.


---

## Project Progress Update (What Is Done Till Now)

### 1. Datasets Audited & Cleaned
Both datasets were audited with **0 null values, 0 duplicates, and 0 missing image files**:

| Dataset | Total Images | Normal (0) | Abnormal / TB (1) | Source |
| :--- | :---: | :---: | :---: | :--- |
| **Montgomery County CXR** | **138** | 80 | 58 | USA (`raddar/tuberculosis-chest-xrays-montgomery`) |
| **Shenzhen Hospital CXR** | **662** | 326 | 336 | China (`raddar/tuberculosis-chest-xrays-shenzhen`) |

### 2. In-Domain Benchmark (Montgomery Only)
- **Raw Baseline vs. Approach A Preprocessing** (Aspect-ratio letterboxing + Median denoising + CLAHE + Unsharp masking).
- Image sharpness (Spatial Frequency) increased from **5.61 → 43.68 (+678%)**, EME local contrast from **33.53 → 37.20 (+10.9%)**.
- Statistical bias audit identified significant **gender bias** ($p = 0.0006$) and **age confounding** ($p < 0.0001$).
- Stratified 5-fold CV (all 138 cases):
  - **Random Forest:** `76.09%` (raw) → **`79.71%`** (prep, τ=0.50) / **`81.88%`** (prep, validated τ=0.41), ROC-AUC **`0.9062`**.
  - **DenseNet-121:** `71.43%` / `0.8177` AUC (raw) → `75.00%` / **`0.9271` AUC** (prep, τ=0.50) → **`82.14%` Acc / `83.33%` Recall** at validated τ=0.38.

### 3. Cross-Dataset & Mixed-Dataset Experiments (Montgomery ↔ Shenzhen)
Initial Random Forest (`64×64` preprocessed pixels) benchmark in `cross_dataset_experiments.py`:

| Experiment | Train N | Test N | Accuracy | Recall | Specificity | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **100% Montgomery → 100% Shenzhen** | 138 | 662 | 57.25% | 80.65% | 33.13% | 0.6214 |
| **100% Shenzhen → 100% Montgomery** | 662 | 138 | 52.90% | 89.66% | 26.25% | 0.6718 |
| **Train (60% Mont + 40% Shen) → Test (40% Mont + 60% Shen)** | 346 | 454 | **76.21%** | 74.78% | 77.63% | **0.8233** |
| **Train (40% Mont + 60% Shen) → Test (60% Mont + 40% Shen)** | 454 | 346 | **78.90%** | 77.98% | 79.78% | **0.8612** |

### 4. Improving Pure Cross-Dataset Transfer (100% Montgomery → 100% Shenzhen)
Zero-leakage pipeline (strict source-only 5-fold CV hyperparameter tuning inside Montgomery, zero peeking at Shenzhen labels) across domain-invariant preprocessing (border auto-crop + 1st–99th percentile clipping + letterboxing + CLAHE + unsharp mask), engineered radiomics/asymmetry/texture features, ImageNet CNNs, Vision Transformers, and CXR-pretrained **TorchXRayVision**:

| Stage / Backbone | Best Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (64×64 pixels) | Random Forest (no tuning) | 57.25% | 55.42% | 80.65% | 33.13% | 0.6570 | 0.6214 |
| ImageNet DenseNet-121 (1024d) | LogReg (C=0.05, source_only) | 68.13% | 77.78% | 52.08% | 84.66% | 0.6239 | 0.7534 |
| ImageNet DenseNet-121 Fine-Tuned | End-to-end (8ep) | 64.50% | 60.86% | 84.23% | 44.17% | 0.7066 | 0.7717 |
| ImageNet DenseNet + ResNet + Radiomics (3100d) | PCA(64) + MLP(128) | 70.54% | 73.90% | 64.88% | 76.38% | 0.6910 | 0.7602 |
| ImageNet Swin-T (768d) | PCA(64) + MLP(128, aligned) | 69.03% | 73.65% | 60.71% | 77.61% | 0.6656 | 0.7639 |
| ImageNet ViT+Swin+DN+RN (4608d) | Tuned SVM-RBF / LogReg | 69.18% | 71.15% | 66.07% | 72.39% | 0.6852 | 0.7740 |
| **CXR-Pretrained TXV DenseNet-121 (1024d, TTA)** | **Tuned LogReg (C=0.001, aligned)** | **76.74%** | **79.74%** | **72.62%** | **80.98%** | **0.7601** | **0.8467** |
| **TXV + ViT-B/16 Fusion (1792d)** | **Tuned SVM-RBF (C=1.0, aligned)** | 75.68% | **85.71%** | 62.50% | **89.26%** | 0.7229 | **0.8472** |

### New Scripts & Result Files Added
- `cross_dataset_experiments.py` → `benchmark_output/cross_dataset_montgomery_shenzhen_results.csv`
- `improve_cross_dataset.py` → `benchmark_output/cross_dataset_improved_results.csv`
- `optimize_montgomery_to_shenzhen.py` → `benchmark_output/montgomery_to_shenzhen_optimized_results.csv`
- `vit_cross_dataset.py` → `benchmark_output/vit_swin_montgomery_to_shenzhen_results.csv`
- `cxr_pretrained_benchmark.py` → `benchmark_output/txv_montgomery_to_shenzhen_results.csv`
- `txv_fusion_benchmark.py` → `benchmark_output/txv_multibackbone_fusion_results.csv`

---

## Roadmap (What We Are Planning Next)

1. **Approach B — Lung-Mask Segmentation:** Apply anatomical lung segmentation masks to both Montgomery and Shenzhen to remove hospital-specific borders, markers (`L`/`R`), neck, and arms before running TorchXRayVision.
2. **Fine-Tune TorchXRayVision DenseNet-121:** Lightly fine-tune the last dense block (`denseblock4` + `norm5`) on Montgomery (and evaluate reverse direction 100% Shenzhen → 100% Montgomery) with strong regularization and augmentation.
3. **Target 80%+ Cross-Dataset Accuracy:** Combine lung-masked preprocessing + CXR-pretrained fine-tuning + source-CV threshold calibration.
4. **Explainability (Grad-CAM):** Visualize saliency maps on unseen Shenzhen test cases to verify the model focuses on pulmonary lesions rather than non-lung artifacts.
5. **Higher-Resolution Evaluation (`512 × 512`):** Benchmark whether higher spatial resolution improves detection of subtle nodules and apical cavities.
