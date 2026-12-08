import os, time
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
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

# Stratified 80/20 train/test split (exact same test set as before)
train_df, test_df = train_test_split(
    df, test_size=0.20, random_state=SEED, stratify=df["label"]
)

# -------------------------------------------------------------
# 1. Custom Lightweight CNN Architecture for Medical CXR
# -------------------------------------------------------------
class TuberculosisCNN(nn.Module):
    def __init__(self):
        super(TuberculosisCNN, self).__init__()
        # Block 1
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2) # 64 -> 32
        
        # Block 2
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2) # 32 -> 16
        
        # Block 3
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2) # 16 -> 8
        
        # Global Pooling + Classifier Head
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

# -------------------------------------------------------------
# 2. Datasets: Raw vs Preprocessed
# -------------------------------------------------------------
class CXRDataset(Dataset):
    def __init__(self, dataframe, img_dir, preprocess=False, target_size=(64, 64)):
        self.df = dataframe.reset_index(drop=True)
        self.img_dir = img_dir
        self.preprocess = preprocess
        self.target_size = target_size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        p = os.path.join(self.img_dir, row["study_id"])
        raw = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        
        if self.preprocess:
            # Letterbox + CLAHE + Sharpening
            h, w = raw.shape
            scale = min(self.target_size[0] / h, self.target_size[1] / w)
            nh, nw = int(h * scale), int(w * scale)
            resized = cv2.resize(raw, (nw, nh), interpolation=cv2.INTER_AREA)
            padded = np.zeros(self.target_size, dtype=np.uint8)
            padded[(self.target_size[0]-nh)//2:(self.target_size[0]-nh)//2+nh,
                   (self.target_size[1]-nw)//2:(self.target_size[1]-nw)//2+nw] = resized
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(padded)
            blur = cv2.GaussianBlur(clahe, (3, 3), 1.0)
            img = cv2.addWeighted(clahe, 1.4, blur, -0.4, 0)
        else:
            # Raw direct stretch
            img = cv2.resize(raw, self.target_size, interpolation=cv2.INTER_LINEAR)
            
        tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0) / 255.0
        label = torch.tensor(row["label"], dtype=torch.float32)
        return tensor, label

def train_and_eval_cnn(preprocess_flag, name):
    print(f"\n--- Training CNN: {name} ---")
    train_ds = CXRDataset(train_df, img_dir, preprocess=preprocess_flag)
    test_ds = CXRDataset(test_df, img_dir, preprocess=preprocess_flag)
    
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)
    
    torch.manual_seed(SEED)
    model = TuberculosisCNN()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    
    model.train()
    epochs = 25
    for epoch in range(epochs):
        for imgs, lbls in train_loader:
            optimizer.zero_grad()
            outs = model(imgs).squeeze(1)
            loss = criterion(outs, lbls)
            loss.backward()
            optimizer.step()
            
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
    t0 = time.time()
    res_raw = train_and_eval_cnn(preprocess_flag=False, name="CNN (Raw Baseline - No Preprocessing)")
    res_prep = train_and_eval_cnn(preprocess_flag=True, name="CNN (Preprocessed - CLAHE + Letterbox + Sharpen)")
    
    cnn_results_df = pd.DataFrame([res_raw, res_prep])
    cnn_results_df.to_csv(os.path.join(out_dir, "cnn_pipeline_comparison.csv"), index=False)
    
    print("\n" + "="*80)
    print(f"CNN COMPARISON RESULTS (Completed in {time.time()-t0:.2f}s):")
    print("="*80)
    print(cnn_results_df.to_string(index=False))
