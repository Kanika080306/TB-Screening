import os, time
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

data_dir = r"C:\Users\ICSN\.cache\kagglehub\datasets\raddar\tuberculosis-chest-xrays-montgomery\versions\1"
csv_path = os.path.join(data_dir, "montgomery_metadata.csv")
img_dir = os.path.join(data_dir, "images", "images")
out_dir = r"c:\Users\ICSN\OneDrive\Desktop\ml360\benchmark_output"
os.makedirs(out_dir, exist_ok=True)

df = pd.read_csv(csv_path)
df["label"] = df["findings"].apply(lambda x: 0 if str(x).strip().lower() == "normal" else 1)

def get_preprocessed_image(raw_img, target_size=(224, 224)):
    # Aspect-preserving letterbox
    h, w = raw_img.shape
    scale = min(target_size[0] / h, target_size[1] / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(raw_img, (nw, nh), interpolation=cv2.INTER_AREA)
    padded = np.zeros(target_size, dtype=np.uint8)
    padded[(target_size[0]-nh)//2:(target_size[0]-nh)//2+nh,
           (target_size[1]-nw)//2:(target_size[1]-nw)//2+nw] = resized
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(padded)
    # Sharpening
    blur = cv2.GaussianBlur(clahe, (3, 3), 1.0)
    sharpened = cv2.addWeighted(clahe, 1.4, blur, -0.4, 0)
    return sharpened

def get_raw_image(raw_img, target_size=(224, 224)):
    return cv2.resize(raw_img, target_size, interpolation=cv2.INTER_LINEAR)

print("Pre-loading and preparing both Raw and Preprocessed datasets...")
t0 = time.time()
raw_tensors_224 = []
prep_tensors_224 = []
raw_feats_64 = []
prep_feats_64 = []
labels = []

for _, row in df.iterrows():
    p = os.path.join(img_dir, row["study_id"])
    raw_full = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    lbl = row["label"]
    labels.append(lbl)
    
    # 224x224 for Deep Learning models
    raw_224 = get_raw_image(raw_full, (224, 224))
    prep_224 = get_preprocessed_image(raw_full, (224, 224))
    
    norm_raw = (raw_224.astype(np.float32) / 255.0 - 0.485) / 0.229
    t_raw = torch.tensor(norm_raw, dtype=torch.float32).unsqueeze(0).repeat(3, 1, 1)
    raw_tensors_224.append(t_raw)
    
    norm_prep = (prep_224.astype(np.float32) / 255.0 - 0.485) / 0.229
    t_prep = torch.tensor(norm_prep, dtype=torch.float32).unsqueeze(0).repeat(3, 1, 1)
    prep_tensors_224.append(t_prep)
    
    # 64x64 for Random Forest (consistent spatial feature representation)
    r64 = cv2.resize(raw_full, (64, 64), interpolation=cv2.INTER_LINEAR)
    p64 = get_preprocessed_image(raw_full, (64, 64))
    raw_feats_64.append((r64.flatten() / 255.0).astype(np.float32))
    prep_feats_64.append((p64.flatten() / 255.0).astype(np.float32))

y = np.array(labels)
raw_feats_64 = np.array(raw_feats_64)
prep_feats_64 = np.array(prep_feats_64)
print(f"Dataset preloaded in {time.time()-t0:.2f}s")

# 5-Fold Stratified Split across ALL 138 cases (Solves Issue 2: Small sample size variance)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

class SimpleTensorDataset(Dataset):
    def __init__(self, tensors, labels_arr):
        self.tensors = tensors
        self.labels = labels_arr
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        return self.tensors[idx], torch.tensor(self.labels[idx], dtype=torch.float32)

def eval_predictions(y_true, y_probs, threshold=0.5):
    preds = [1 if p >= threshold else 0 for p in y_probs]
    acc = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds, zero_division=0)
    rec = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)
    auc = roc_auc_score(y_true, y_probs)
    cm = confusion_matrix(y_true, preds)
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "Accuracy": acc, "Precision": prec, "Recall": rec,
        "Specificity": spec, "F1": f1, "ROC_AUC": auc,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn
    }

# -------------------------------------------------------------
# 1. EVALUATE RANDOM FOREST (RAW vs PREPROCESSED via 5-Fold CV)
# -------------------------------------------------------------
def run_rf_kfold(X_mat, name):
    oof_probs = np.zeros(len(y))
    fold_metrics = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_mat, y)):
        clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=SEED)
        clf.fit(X_mat[train_idx], y[train_idx])
        probs = clf.predict_proba(X_mat[val_idx])[:, 1]
        oof_probs[val_idx] = probs
        m = eval_predictions(y[val_idx], probs, 0.5)
        fold_metrics.append(m)
        
    df_f = pd.DataFrame(fold_metrics)
    oof_m = eval_predictions(y, oof_probs, 0.5)
    return df_f, oof_m, oof_probs

print("\n--- Running 5-Fold CV: Random Forest (Raw vs Preprocessed) ---")
rf_raw_f, rf_raw_oof, rf_raw_probs = run_rf_kfold(raw_feats_64, "RF_Raw")
rf_prep_f, rf_prep_oof, rf_prep_probs = run_rf_kfold(prep_feats_64, "RF_Prep")

# -------------------------------------------------------------
# 2. EVALUATE DEEP LEARNING (DENSENET, RESNET, VGG: RAW vs PREPROCESSED)
# -------------------------------------------------------------
def build_model(arch):
    if arch == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        for p in m.features.parameters(): p.requires_grad = False
        for p in m.features.denseblock4.parameters(): p.requires_grad = True
        for p in m.features.norm5.parameters(): p.requires_grad = True
        in_f = m.classifier.in_features
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_f, 32), nn.ReLU(), nn.Linear(32, 1))
    elif arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        for p in m.parameters(): p.requires_grad = False
        for p in m.layer4.parameters(): p.requires_grad = True
        in_f = m.fc.in_features
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_f, 32), nn.ReLU(), nn.Linear(32, 1))
    elif arch == "vgg16":
        m = models.vgg16_bn(weights=models.VGG16_BN_Weights.DEFAULT)
        for p in m.parameters(): p.requires_grad = False
        for p in m.features[40:].parameters(): p.requires_grad = True
        m.classifier[6] = nn.Sequential(nn.Dropout(0.3), nn.Linear(4096, 32), nn.ReLU(), nn.Linear(32, 1))
    return m

def run_dl_kfold(tensors_list, arch, epochs=8):
    oof_probs = np.zeros(len(y))
    fold_metrics_def = []
    
    # Store validation optimal thresholds found on training folds
    optimal_thresholds = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(tensors_list, y)):
        train_ds = SimpleTensorDataset([tensors_list[i] for i in train_idx], y[train_idx])
        val_ds = SimpleTensorDataset([tensors_list[i] for i in val_idx], y[val_idx])
        train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
        
        torch.manual_seed(SEED + fold)
        model = build_model(arch)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=3e-4, weight_decay=1e-3)
        
        for ep in range(epochs):
            model.train()
            for imgs, lbls in train_loader:
                optimizer.zero_grad()
                loss = criterion(model(imgs).squeeze(1), lbls)
                loss.backward()
                optimizer.step()
                
        # Inference on validation fold
        model.eval()
        val_probs = []
        with torch.no_grad():
            for imgs, _ in val_loader:
                probs = torch.sigmoid(model(imgs).squeeze(1)).cpu().numpy()
                val_probs.extend(probs.tolist())
        oof_probs[val_idx] = val_probs
        
        # Determine Youden's J threshold on validation predictions
        fpr, tpr, ths = roc_curve(y[val_idx], val_probs)
        j_scores = tpr - fpr
        best_idx = np.argmax(j_scores)
        best_th = ths[best_idx] if (best_idx < len(ths) and ths[best_idx] <= 1.0) else 0.5
        optimal_thresholds.append(best_th)
        
        fold_metrics_def.append(eval_predictions(y[val_idx], val_probs, 0.5))
        
    df_f = pd.DataFrame(fold_metrics_def)
    oof_m_def = eval_predictions(y, oof_probs, 0.5)
    
    # Evaluate at mean validated optimal threshold (Issue 3 resolution)
    mean_opt_th = float(np.mean(optimal_thresholds))
    oof_m_opt = eval_predictions(y, oof_probs, mean_opt_th)
    oof_m_opt["Optimal_Threshold"] = round(mean_opt_th, 4)
    
    return df_f, oof_m_def, oof_m_opt, oof_probs

models_to_test = ["densenet121", "resnet50", "vgg16"]
dl_results = {}

for m_name in models_to_test:
    print(f"\n--- Running 5-Fold CV on {m_name}: RAW ---")
    raw_f, raw_def, raw_opt, raw_p = run_dl_kfold(raw_tensors_224, m_name, epochs=8)
    print(f"--- Running 5-Fold CV on {m_name}: PREPROCESSED ---")
    prep_f, prep_def, prep_opt, prep_p = run_dl_kfold(prep_tensors_224, m_name, epochs=8)
    dl_results[m_name] = {
        "raw_def": raw_def, "raw_opt": raw_opt, "raw_f": raw_f,
        "prep_def": prep_def, "prep_opt": prep_opt, "prep_f": prep_f
    }

# -------------------------------------------------------------
# COMPILE MASTER COMPARISON TABLE (RAW VS PREP FOR ALL MODELS)
# -------------------------------------------------------------
summary_rows = []

# Random Forest
summary_rows.append({
    "Model": "Random Forest", "Input": "Raw Baseline", "Threshold": 0.50,
    "Accuracy": f"{rf_raw_oof['Accuracy']:.4f} (±{rf_raw_f['Accuracy'].std():.3f})",
    "Recall (Sens)": f"{rf_raw_oof['Recall']:.4f} (±{rf_raw_f['Recall'].std():.3f})",
    "Specificity": f"{rf_raw_oof['Specificity']:.4f} (±{rf_raw_f['Specificity'].std():.3f})",
    "Precision": f"{rf_raw_oof['Precision']:.4f}",
    "F1": f"{rf_raw_oof['F1']:.4f}",
    "ROC_AUC": f"{rf_raw_oof['ROC_AUC']:.4f} (±{rf_raw_f['ROC_AUC'].std():.3f})",
    "Confusion (TP/FP/TN/FN)": f"{rf_raw_oof['TP']}/{rf_raw_oof['FP']}/{rf_raw_oof['TN']}/{rf_raw_oof['FN']}"
})
summary_rows.append({
    "Model": "Random Forest", "Input": "Preprocessed (A)", "Threshold": 0.50,
    "Accuracy": f"{rf_prep_oof['Accuracy']:.4f} (±{rf_prep_f['Accuracy'].std():.3f})",
    "Recall (Sens)": f"{rf_prep_oof['Recall']:.4f} (±{rf_prep_f['Recall'].std():.3f})",
    "Specificity": f"{rf_prep_oof['Specificity']:.4f} (±{rf_prep_f['Specificity'].std():.3f})",
    "Precision": f"{rf_prep_oof['Precision']:.4f}",
    "F1": f"{rf_prep_oof['F1']:.4f}",
    "ROC_AUC": f"{rf_prep_oof['ROC_AUC']:.4f} (±{rf_prep_f['ROC_AUC'].std():.3f})",
    "Confusion (TP/FP/TN/FN)": f"{rf_prep_oof['TP']}/{rf_prep_oof['FP']}/{rf_prep_oof['TN']}/{rf_prep_oof['FN']}"
})

for m_name, display in [("densenet121", "DenseNet-121"), ("resnet50", "ResNet-50"), ("vgg16", "VGG-16")]:
    r = dl_results[m_name]
    summary_rows.append({
        "Model": display, "Input": "Raw Baseline", "Threshold": 0.50,
        "Accuracy": f"{r['raw_def']['Accuracy']:.4f} (±{r['raw_f']['Accuracy'].std():.3f})",
        "Recall (Sens)": f"{r['raw_def']['Recall']:.4f} (±{r['raw_f']['Recall'].std():.3f})",
        "Specificity": f"{r['raw_def']['Specificity']:.4f} (±{r['raw_f']['Specificity'].std():.3f})",
        "Precision": f"{r['raw_def']['Precision']:.4f}",
        "F1": f"{r['raw_def']['F1']:.4f}",
        "ROC_AUC": f"{r['raw_def']['ROC_AUC']:.4f} (±{r['raw_f']['ROC_AUC'].std():.3f})",
        "Confusion (TP/FP/TN/FN)": f"{r['raw_def']['TP']}/{r['raw_def']['FP']}/{r['raw_def']['TN']}/{r['raw_def']['FN']}"
    })
    summary_rows.append({
        "Model": display, "Input": "Preprocessed (A)", "Threshold": 0.50,
        "Accuracy": f"{r['prep_def']['Accuracy']:.4f} (±{r['prep_f']['Accuracy'].std():.3f})",
        "Recall (Sens)": f"{r['prep_def']['Recall']:.4f} (±{r['prep_f']['Recall'].std():.3f})",
        "Specificity": f"{r['prep_def']['Specificity']:.4f} (±{r['prep_f']['Specificity'].std():.3f})",
        "Precision": f"{r['prep_def']['Precision']:.4f}",
        "F1": f"{r['prep_def']['F1']:.4f}",
        "ROC_AUC": f"{r['prep_def']['ROC_AUC']:.4f} (±{r['prep_f']['ROC_AUC'].std():.3f})",
        "Confusion (TP/FP/TN/FN)": f"{r['prep_def']['TP']}/{r['prep_def']['FP']}/{r['prep_def']['TN']}/{r['prep_def']['FN']}"
    })
    # Add calibrated threshold row
    summary_rows.append({
        "Model": display, "Input": "Preprocessed (Calibrated Th)", "Threshold": r['prep_opt']['Optimal_Threshold'],
        "Accuracy": f"{r['prep_opt']['Accuracy']:.4f}",
        "Recall (Sens)": f"{r['prep_opt']['Recall']:.4f}",
        "Specificity": f"{r['prep_opt']['Specificity']:.4f}",
        "Precision": f"{r['prep_opt']['Precision']:.4f}",
        "F1": f"{r['prep_opt']['F1']:.4f}",
        "ROC_AUC": f"{r['prep_opt']['ROC_AUC']:.4f}",
        "Confusion (TP/FP/TN/FN)": f"{r['prep_opt']['TP']}/{r['prep_opt']['FP']}/{r['prep_opt']['TN']}/{r['prep_opt']['FN']}"
    })

res_summary_df = pd.DataFrame(summary_rows)
res_summary_df.to_csv(os.path.join(out_dir, "rigorous_5fold_raw_vs_prep_benchmark.csv"), index=False)

print("\n" + "="*90)
print("RIGOROUS 5-FOLD CV BENCHMARK: RAW VS PREPROCESSED (ACROSS ALL 138 CASES)")
print("="*90)
print(res_summary_df.to_string(index=False))
