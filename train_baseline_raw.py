import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

# Set fixed seeds for reproducibility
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

class RawCXRDataset(Dataset):
    """
    BASELINE (WITHOUT PREPROCESSING):
    - Direct bilinear resize to 224x224 (no aspect-ratio preservation -> geometric warping)
    - No contrast adjustment / no CLAHE / no sharpening
    - Standard pixel scale to [0, 1] and replicated across 3 channels
    """
    def __init__(self, dataframe, img_dir, target_size=(224, 224)):
        self.df = dataframe.reset_index(drop=True)
        self.img_dir = img_dir
        self.target_size = target_size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = os.path.join(self.img_dir, row["study_id"])
        # Read raw grayscale
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        
        # Raw resize (direct non-uniform stretching)
        img_resized = cv2.resize(img, self.target_size, interpolation=cv2.INTER_LINEAR)
        
        # Raw normalization to [0, 1]
        tensor = torch.tensor(img_resized, dtype=torch.float32) / 255.0
        # Broadcast 1 channel -> 3 channels for backbone
        tensor = tensor.unsqueeze(0).repeat(3, 1, 1)
        
        label = torch.tensor(row["label"], dtype=torch.float32)
        return tensor, label

def get_model():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    # Replace classification head
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 1)
    return model

def train_and_eval_folds():
    print("=" * 60)
    print("STARTING BASELINE TRAINING: WITHOUT PREPROCESSING (RAW)")
    print("Strategy: 5-Fold Stratified Cross-Validation on ResNet-18")
    print("=" * 60)
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_metrics = []
    
    all_targets = []
    all_preds = []
    all_probs = []

    device = torch.device("cpu")
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["label"])):
        print(f"\n--- FOLD {fold + 1} / 5 ---")
        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]
        
        train_loader = DataLoader(RawCXRDataset(train_df, img_dir), batch_size=16, shuffle=True)
        val_loader = DataLoader(RawCXRDataset(val_df, img_dir), batch_size=16, shuffle=False)
        
        model = get_model().to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
        
        # Train for 8 epochs per fold (fast and prevents overfitting on small 138-sample dataset)
        num_epochs = 8
        model.train()
        for epoch in range(num_epochs):
            running_loss = 0.0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images).squeeze(1)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * len(labels)
            
        # Evaluation
        model.eval()
        val_targets, val_probs = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                logits = model(images).squeeze(1)
                probs = torch.sigmoid(logits).cpu().numpy()
                val_probs.extend(probs.tolist())
                val_targets.extend(labels.numpy().tolist())
                
        preds = [1 if p >= 0.5 else 0 for p in val_probs]
        acc = accuracy_score(val_targets, preds)
        rec = recall_score(val_targets, preds, zero_division=0)
        prec = precision_score(val_targets, preds, zero_division=0)
        f1 = f1_score(val_targets, preds, zero_division=0)
        auc = roc_auc_score(val_targets, val_probs)
        
        fold_metrics.append({
            "Fold": fold + 1,
            "Accuracy": acc,
            "Precision": prec,
            "Recall_Sensitivity": rec,
            "F1_Score": f1,
            "ROC_AUC": auc
        })
        print(f"Fold {fold + 1} Results -> Acc: {acc:.4f} | Recall: {rec:.4f} | Prec: {prec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")
        
        all_targets.extend(val_targets)
        all_preds.extend(preds)
        all_probs.extend(val_probs)

    metrics_df = pd.DataFrame(fold_metrics)
    metrics_df.to_csv(os.path.join(out_dir, "raw_baseline_model_metrics.csv"), index=False)
    
    print("\n" + "=" * 60)
    print("OVERALL 5-FOLD BASELINE RESULTS (WITHOUT PREPROCESSING):")
    print("=" * 60)
    means = metrics_df.mean(numeric_only=True)
    stds = metrics_df.std(numeric_only=True)
    
    for metric in ["Accuracy", "Precision", "Recall_Sensitivity", "F1_Score", "ROC_AUC"]:
        print(f"{metric:20s}: {means[metric]:.4f} +/- {stds[metric]:.4f}")
        
    cm = confusion_matrix(all_targets, all_preds)
    print(f"\nAggregated Out-Of-Fold Confusion Matrix:\n{cm}")
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp)
    print(f"Aggregated Specificity: {spec:.4f}")
    print(f"Aggregated Sensitivity (Recall): {tp / (tp + fn):.4f}")

if __name__ == "__main__":
    train_and_eval_folds()
