import os, time
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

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

# Stratified 80/20 train/test split (exact same test set: 16 Normal, 12 TB)
train_df, test_df = train_test_split(
    df, test_size=0.20, random_state=SEED, stratify=df["label"]
)

# -------------------------------------------------------------
# DenseNet-121 Architecture for CXR Transfer Learning
# -------------------------------------------------------------
def build_densenet121():
    model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    # Freeze feature extraction layers to prevent overfitting on 110 training samples
    for param in model.features.parameters():
        param.requires_grad = False
    
    # Unfreeze the very last dense block (denseblock4) and norm5 for fine-tuning
    for param in model.features.denseblock4.parameters():
        param.requires_grad = True
    for param in model.features.norm5.parameters():
        param.requires_grad = True
        
    # Custom clinical classifier head
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, 64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(64, 1)
    )
    return model

# -------------------------------------------------------------
# Dataset: Preprocessed vs Raw for DenseNet
# -------------------------------------------------------------
class DenseNetCXRDataset(Dataset):
    def __init__(self, dataframe, img_dir, preprocess=True, target_size=(224, 224)):
        self.df = dataframe.reset_index(drop=True)
        self.img_dir = img_dir
        self.preprocess = preprocess
        self.target_size = target_size
        
        # Pre-cache in memory for fast epoch execution
        print(f"Pre-caching {len(self.df)} images (Preprocess={preprocess})...")
        self.tensors = []
        self.labels = []
        for _, row in self.df.iterrows():
            p = os.path.join(self.img_dir, row["study_id"])
            raw = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            
            if self.preprocess:
                # 1. Letterbox
                h, w = raw.shape
                scale = min(self.target_size[0] / h, self.target_size[1] / w)
                nh, nw = int(h * scale), int(w * scale)
                resized = cv2.resize(raw, (nw, nh), interpolation=cv2.INTER_AREA)
                padded = np.zeros(self.target_size, dtype=np.uint8)
                padded[(self.target_size[0]-nh)//2:(self.target_size[0]-nh)//2+nh,
                       (self.target_size[1]-nw)//2:(self.target_size[1]-nw)//2+nw] = resized
                # 2. CLAHE
                clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(padded)
                # 3. Sharpening
                blur = cv2.GaussianBlur(clahe, (3, 3), 1.0)
                img = cv2.addWeighted(clahe, 1.4, blur, -0.4, 0)
            else:
                img = cv2.resize(raw, self.target_size, interpolation=cv2.INTER_LINEAR)
                
            norm = (img.astype(np.float32) / 255.0 - 0.485) / 0.229
            # Broadcast to 3 channels for DenseNet ImageNet weights
            t = torch.tensor(norm, dtype=torch.float32).unsqueeze(0).repeat(3, 1, 1)
            self.tensors.append(t)
            self.labels.append(torch.tensor(row["label"], dtype=torch.float32))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        return self.tensors[idx], self.labels[idx]

def run_densenet_experiment(preprocess_flag, name):
    print(f"\n{'='*70}\nRunning DenseNet-121: {name}\n{'='*70}")
    train_ds = DenseNetCXRDataset(train_df, img_dir, preprocess=preprocess_flag)
    test_ds = DenseNetCXRDataset(test_df, img_dir, preprocess=preprocess_flag)
    
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)
    
    torch.manual_seed(SEED)
    model = build_densenet121()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=3e-4, weight_decay=1e-3)
    
    epochs = 15
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for imgs, lbls in train_loader:
            optimizer.zero_grad()
            outs = model(imgs).squeeze(1)
            loss = criterion(outs, lbls)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(lbls)
            
    # Evaluation
    model.eval()
    test_targets, test_probs = [], []
    with torch.no_grad():
        for imgs, lbls in test_loader:
            outs = model(imgs).squeeze(1)
            probs = torch.sigmoid(outs).cpu().numpy()
            test_probs.extend(probs.tolist())
            test_targets.extend(lbls.numpy().tolist())
            
    preds = [1 if p >= 0.5 else 0 for p in test_probs]
    acc = accuracy_score(test_targets, preds)
    prec = precision_score(test_targets, preds, zero_division=0)
    rec = recall_score(test_targets, preds, zero_division=0)
    f1 = f1_score(test_targets, preds, zero_division=0)
    auc = roc_auc_score(test_targets, test_probs)
    cm = confusion_matrix(test_targets, preds)
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp)
    
    return {
        "Pipeline": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall_Sensitivity": round(rec, 4),
        "Specificity": round(spec, 4),
        "F1_Score": round(f1, 4),
        "ROC_AUC": round(auc, 4),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn
    }

if __name__ == "__main__":
    t_start = time.time()
    res_raw = run_densenet_experiment(preprocess_flag=False, name="DenseNet-121 (Raw Baseline)")
    res_prep = run_densenet_experiment(preprocess_flag=True, name="DenseNet-121 (With Preprocessing)")
    
    df_results = pd.DataFrame([res_raw, res_prep])
    df_results.to_csv(os.path.join(out_dir, "densenet_pipeline_comparison.csv"), index=False)
    
    print("\n" + "="*80)
    print(f"DENSENET-121 EXPERIMENT COMPLETED IN {time.time()-t_start:.2f}s:")
    print("="*80)
    print(df_results.to_string(index=False))
