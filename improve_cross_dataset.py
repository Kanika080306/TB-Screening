import os
import time
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

MONT_DIR = r"C:\Users\ICSN\.cache\kagglehub\datasets\raddar\tuberculosis-chest-xrays-montgomery\versions\1"
SHEN_DIR = r"C:\Users\ICSN\.cache\kagglehub\datasets\raddar\tuberculosis-chest-xrays-shenzhen\versions\1"
OUT_DIR = r"c:\Users\ICSN\OneDrive\Desktop\ml360\benchmark_output"
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}", flush=True)


def auto_crop_borders(img, thresh=10, min_keep_ratio=0.6):
    """Trim pure black / near-black scanner borders to align framing across hospitals."""
    mask = img > thresh
    if not np.any(mask):
        return img
    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    h, w = img.shape
    ch, cw = y1 - y0, x1 - x0
    if ch >= h * min_keep_ratio and cw >= w * min_keep_ratio:
        return img[y0:y1, x0:x1]
    return img


def domain_invariant_preprocess(img_raw, target_size=(224, 224)):
    """
    Domain-invariant CXR preprocessing for cross-hospital generalization:
    1. Auto-crop empty black scanner borders
    2. Percentile intensity clipping (1st-99th) to normalize scanner exposure outliers
    3. Aspect-ratio preserving letterbox resize
    4. Median blur (3x3) for impulse noise removal
    5. CLAHE (clipLimit=2.0, tileGridSize=(8,8)) for local soft-tissue contrast
    6. Gentle unsharp masking
    """
    # Fast pre-downsample before heavy ops (percentile/argwhere) for huge 4K+ CXRs
    h0, w0 = img_raw.shape
    max_side = max(h0, w0)
    if max_side > 512:
        s = 512.0 / max_side
        img_raw = cv2.resize(
            img_raw, (max(1, int(w0 * s)), max(1, int(h0 * s))), interpolation=cv2.INTER_AREA
        )

    cropped = auto_crop_borders(img_raw, thresh=10)

    # Percentile clipping & stretch (on non-zero foreground to ignore any leftover borders)
    fg = cropped[cropped > 5]
    if fg.size > 100:
        p1, p99 = np.percentile(fg, [1, 99])
        if p99 > p1:
            clipped = np.clip(cropped.astype(np.float32), p1, p99)
            cropped = ((clipped - p1) / (p99 - p1) * 255.0).astype(np.uint8)

    # Aspect-ratio preserving letterbox resize
    h, w = cropped.shape
    scale = min(target_size[0] / h, target_size[1] / w)
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    resized = cv2.resize(cropped, (nw, nh), interpolation=cv2.INTER_AREA)

    padded = np.zeros(target_size, dtype=np.uint8)
    top = (target_size[0] - nh) // 2
    left = (target_size[1] - nw) // 2
    padded[top : top + nh, left : left + nw] = resized

    # Denoise + CLAHE + subtle sharpen
    denoised = cv2.medianBlur(padded, 3)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(denoised)
    blur = cv2.GaussianBlur(clahe, (3, 3), 1.0)
    sharpened = cv2.addWeighted(clahe, 1.25, blur, -0.25, 0)
    return sharpened


def load_preprocessed_images(base_dir, csv_name, dataset_name, target_size=(224, 224)):
    df = pd.read_csv(os.path.join(base_dir, csv_name))
    df["label"] = df["findings"].apply(
        lambda x: 0 if str(x).strip().lower() == "normal" else 1
    )
    img_dir = os.path.join(base_dir, "images", "images")

    images = []
    labels = []
    t0 = time.time()
    for _, row in df.iterrows():
        p = os.path.join(img_dir, row["study_id"])
        raw = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if raw is None:
            continue
        prep = domain_invariant_preprocess(raw, target_size=target_size)
        images.append(prep)
        labels.append(int(row["label"]))

    images = np.stack(images, axis=0)
    labels = np.array(labels, dtype=np.int64)
    print(
        f"Loaded {dataset_name}: {images.shape} | TB={labels.sum()}/{len(labels)} in {time.time()-t0:.1f}s",
        flush=True,
    )
    return images, labels


def to_normalized_tensor(img_uint8):
    """Per-image standardized 3-channel tensor for DenseNet-121."""
    x = img_uint8.astype(np.float32) / 255.0
    # Broadcast to 3 channels and apply ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    x3 = np.repeat(x[np.newaxis, :, :], 3, axis=0)
    x3 = (x3 - mean) / std
    return torch.from_numpy(x3)


class ArrayCXRDataset(Dataset):
    def __init__(self, images, labels, augment=False):
        self.images = images
        self.labels = labels
        self.augment = augment
        self.aug = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(
                    degrees=7, translate=(0.04, 0.04), scale=(0.94, 1.06)
                ),
            ]
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]
        if self.augment:
            img = np.array(self.aug(img))
        t = to_normalized_tensor(img)
        return t, torch.tensor(self.labels[idx], dtype=torch.float32)


@torch.no_grad()
def extract_densenet_features(images, backbone, batch_size=32):
    backbone.eval()
    ds = ArrayCXRDataset(images, np.zeros(len(images)), augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    feats = []
    for imgs, _ in loader:
        imgs = imgs.to(DEVICE)
        f = backbone(imgs)
        feats.append(f.cpu().numpy())
    return np.vstack(feats)


def compute_metrics(y_true, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    acc = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds, zero_division=0)
    rec = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)
    auc = roc_auc_score(y_true, probs)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "Accuracy": round(acc * 100, 2),
        "Precision": round(prec * 100, 2),
        "Recall_Sens": round(rec * 100, 2),
        "Specificity": round(spec * 100, 2),
        "F1_Score": round(f1, 4),
        "ROC_AUC": round(auc, 4),
        "TP/FP/TN/FN": f"{tp}/{fp}/{tn}/{fn}",
    }


def eval_feature_classifiers(X_tr, y_tr, X_te, y_te, exp_label):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    clfs = {
        "DenseNet121_Feat + LogReg(C=0.05)": LogisticRegression(
            C=0.05, max_iter=1000, class_weight="balanced", random_state=SEED
        ),
        "DenseNet121_Feat + SVM(RBF)": SVC(
            C=1.0,
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=SEED,
        ),
        "DenseNet121_Feat + RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            class_weight="balanced",
            random_state=SEED,
        ),
    }

    rows = []
    for name, clf in clfs.items():
        clf.fit(X_tr_s, y_tr)
        probs = clf.predict_proba(X_te_s)[:, 1]
        m = compute_metrics(y_te, probs)
        row = {
            "Experiment": exp_label,
            "Method": name,
            "Train_N": len(y_tr),
            "Test_N": len(y_te),
            **m,
        }
        rows.append(row)
        print(
            f"  [{exp_label}] {name:34s} | Acc: {m['Accuracy']:6.2f}% | Rec: {m['Recall_Sens']:6.2f}% | Spec: {m['Specificity']:6.2f}% | AUC: {m['ROC_AUC']:.4f}",
            flush=True,
        )
    return rows


def build_finetune_densenet():
    m = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    for p in m.features.parameters():
        p.requires_grad = False
    # Unfreeze last dense block + norm5 for domain-adaptive fine-tuning
    for p in m.features.denseblock4.parameters():
        p.requires_grad = True
    for p in m.features.norm5.parameters():
        p.requires_grad = True
    in_f = m.classifier.in_features
    m.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_f, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 1),
    )
    return m


def finetune_and_eval(X_tr_img, y_tr, X_te_img, y_te, exp_label, epochs=8, lr=1e-4):
    torch.manual_seed(SEED)
    train_ds = ArrayCXRDataset(X_tr_img, y_tr, augment=True)
    test_ds = ArrayCXRDataset(X_te_img, y_te, augment=False)
    train_loader = DataLoader(train_ds, batch_size=24, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    model = build_finetune_densenet().to(DEVICE)

    # Class-weighted BCE loss to handle imbalance cleanly
    n_pos = max(1, int(y_tr.sum()))
    n_neg = max(1, int(len(y_tr) - n_pos))
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    params = [
        {
            "params": [
                p for n, p in model.named_parameters() if p.requires_grad and "classifier" in n
            ],
            "lr": lr * 5,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if p.requires_grad and "classifier" not in n
            ],
            "lr": lr,
        },
    ]
    optimizer = torch.optim.AdamW(params, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        running_loss = 0.0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
            optimizer.zero_grad()
            logits = model(imgs).squeeze(1)
            loss = criterion(logits, lbls)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(lbls)
        scheduler.step()
        if (ep + 1) in {1, epochs // 2, epochs}:
            print(
                f"    [{exp_label}] Epoch {ep+1}/{epochs} | Train Loss: {running_loss/len(y_tr):.4f}",
                flush=True,
            )

    model.eval()
    probs = []
    with torch.no_grad():
        for imgs, _ in test_loader:
            imgs = imgs.to(DEVICE)
            p = torch.sigmoid(model(imgs).squeeze(1)).cpu().numpy()
            probs.extend(p.tolist())
    probs = np.array(probs)
    m = compute_metrics(y_te, probs)
    print(
        f"  [{exp_label}] DenseNet121_FineTuned ({epochs}ep)     | Acc: {m['Accuracy']:6.2f}% | Rec: {m['Recall_Sens']:6.2f}% | Spec: {m['Specificity']:6.2f}% | AUC: {m['ROC_AUC']:.4f} | Time: {time.time()-t0:.1f}s",
        flush=True,
    )
    return {
        "Experiment": exp_label,
        "Method": f"DenseNet121_FineTuned ({epochs}ep)",
        "Train_N": len(y_tr),
        "Test_N": len(y_te),
        **m,
    }


def main():
    print("=== CROSS-DATASET IMPROVEMENT PIPELINE (MONTGOMERY <-> SHENZHEN) ===", flush=True)
    # 1. Load & cache preprocessed 224x224 images
    cache_path = os.path.join(OUT_DIR, "prep224_domain_inv_cache.npz")
    if os.path.exists(cache_path):
        data = np.load(cache_path)
        mont_imgs, mont_y = data["mont_imgs"], data["mont_y"]
        shen_imgs, shen_y = data["shen_imgs"], data["shen_y"]
        print("Loaded preprocessed image cache.", flush=True)
    else:
        mont_imgs, mont_y = load_preprocessed_images(
            MONT_DIR, "montgomery_metadata.csv", "Montgomery"
        )
        shen_imgs, shen_y = load_preprocessed_images(
            SHEN_DIR, "shenzhen_metadata.csv", "Shenzhen"
        )
        np.savez_compressed(
            cache_path,
            mont_imgs=mont_imgs,
            mont_y=mont_y,
            shen_imgs=shen_imgs,
            shen_y=shen_y,
        )
        print(f"Saved cache to {cache_path}", flush=True)

    # 2. Extract frozen DenseNet-121 embeddings (1024-dim)
    feat_cache = os.path.join(OUT_DIR, "densenet121_feats_cache.npz")
    if os.path.exists(feat_cache):
        fdata = np.load(feat_cache)
        mont_f, shen_f = fdata["mont_f"], fdata["shen_f"]
        print("Loaded DenseNet-121 feature cache.", flush=True)
    else:
        print("\nExtracting 1024-dim DenseNet-121 features...", flush=True)
        t0 = time.time()
        backbone = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        backbone.classifier = nn.Identity()
        backbone = backbone.to(DEVICE)
        mont_f = extract_densenet_features(mont_imgs, backbone)
        shen_f = extract_densenet_features(shen_imgs, backbone)
        np.savez_compressed(feat_cache, mont_f=mont_f, shen_f=shen_f)
        print(
            f"Feature extraction done in {time.time()-t0:.1f}s | Shapes: Mont={mont_f.shape}, Shen={shen_f.shape}",
            flush=True,
        )

    all_rows = [
        {
            "Experiment": "100% Montgomery -> 100% Shenzhen",
            "Method": "Baseline: RF (64x64 pixels)",
            "Train_N": 138,
            "Test_N": 662,
            "Accuracy": 57.25,
            "Precision": 55.42,
            "Recall_Sens": 80.65,
            "Specificity": 33.13,
            "F1_Score": 0.6570,
            "ROC_AUC": 0.6214,
            "TP/FP/TN/FN": "271/218/108/65",
        },
        {
            "Experiment": "100% Shenzhen -> 100% Montgomery",
            "Method": "Baseline: RF (64x64 pixels)",
            "Train_N": 662,
            "Test_N": 138,
            "Accuracy": 52.90,
            "Precision": 46.85,
            "Recall_Sens": 89.66,
            "Specificity": 26.25,
            "F1_Score": 0.6154,
            "ROC_AUC": 0.6718,
            "TP/FP/TN/FN": "52/59/21/6",
        },
    ]

    print("\n--- STEP 2: FEATURE EXTRACTION CLASSIFIERS ---", flush=True)
    all_rows.extend(
        eval_feature_classifiers(
            mont_f, mont_y, shen_f, shen_y, "100% Montgomery -> 100% Shenzhen"
        )
    )
    all_rows.extend(
        eval_feature_classifiers(
            shen_f, shen_y, mont_f, mont_y, "100% Shenzhen -> 100% Montgomery"
        )
    )

    # Save intermediate results right away
    out_csv = os.path.join(OUT_DIR, "cross_dataset_improved_results.csv")
    pd.DataFrame(all_rows).to_csv(out_csv, index=False)
    print(f"\nSaved intermediate feature-extraction results to {out_csv}", flush=True)

    print("\n--- STEP 3: DENSENET-121 FINE-TUNING ---", flush=True)
    all_rows.append(
        finetune_and_eval(
            mont_imgs,
            mont_y,
            shen_imgs,
            shen_y,
            "100% Montgomery -> 100% Shenzhen",
            epochs=8,
            lr=1e-4,
        )
    )
    all_rows.append(
        finetune_and_eval(
            shen_imgs,
            shen_y,
            mont_imgs,
            mont_y,
            "100% Shenzhen -> 100% Montgomery",
            epochs=5,
            lr=1e-4,
        )
    )

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(out_csv, index=False)
    print("\n" + "=" * 110, flush=True)
    print("FINAL CROSS-DATASET IMPROVEMENT RESULTS (100% -> 100%)", flush=True)
    print("=" * 110, flush=True)
    print(res_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
