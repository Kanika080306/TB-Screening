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

train_df, test_df = train_test_split(
    df, test_size=0.20, random_state=SEED, stratify=df["label"]
)

class PreprocessedDataset(Dataset):
    def __init__(self, dataframe, img_dir, target_size=(224, 224)):
        self.df = dataframe.reset_index(drop=True)
        self.img_dir = img_dir
        self.target_size = target_size
        self.tensors = []
        self.labels = []
        
        for _, row in self.df.iterrows():
            p = os.path.join(self.img_dir, row["study_id"])
            raw = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            
            # Letterbox
            h, w = raw.shape
            scale = min(self.target_size[0] / h, self.target_size[1] / w)
            nh, nw = int(h * scale), int(w * scale)
            resized = cv2.resize(raw, (nw, nh), interpolation=cv2.INTER_AREA)
            padded = np.zeros(self.target_size, dtype=np.uint8)
            padded[(self.target_size[0]-nh)//2:(self.target_size[0]-nh)//2+nh,
                   (self.target_size[1]-nw)//2:(self.target_size[1]-nw)//2+nw] = resized
            
            # CLAHE + Sharpening
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(padded)
            blur = cv2.GaussianBlur(clahe, (3, 3), 1.0)
            img = cv2.addWeighted(clahe, 1.4, blur, -0.4, 0)
            
            norm = (img.astype(np.float32) / 255.0 - 0.485) / 0.229
            t = torch.tensor(norm, dtype=torch.float32).unsqueeze(0).repeat(3, 1, 1)
            self.tensors.append(t)
            self.labels.append(torch.tensor(row["label"], dtype=torch.float32))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        return self.tensors[idx], self.labels[idx]

print("Pre-caching dataset...")
train_ds = PreprocessedDataset(train_df, img_dir)
test_ds = PreprocessedDataset(test_df, img_dir)

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

def get_resnet50():
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.layer4.parameters():
        param.requires_grad = True
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, 64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(64, 1)
    )
    return model

def get_vgg16():
    model = models.vgg16_bn(weights=models.VGG16_BN_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    # Unfreeze last conv block
    for param in model.features[40:].parameters():
        param.requires_grad = True
    model.classifier[6] = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(4096, 64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(64, 1)
    )
    return model

def train_eval(model_builder, name, epochs=12):
    print(f"\n--- Training {name} ---")
    torch.manual_seed(SEED)
    model = model_builder()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=2e-4, weight_decay=1e-3)
    
    for epoch in range(epochs):
        model.train()
        for imgs, lbls in train_loader:
            optimizer.zero_grad()
            outs = model(imgs).squeeze(1)
            loss = criterion(outs, lbls)
            loss.backward()
            optimizer.step()
            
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
        "Model": name,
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
    res_vgg = train_eval(get_vgg16, "VGG-16 (with BN)")
    res_res50 = train_eval(get_resnet50, "ResNet-50")
    
    # Load previous DenseNet and Random Forest for full comparison
    dense_path = os.path.join(out_dir, "densenet_pipeline_comparison.csv")
    rf_path = os.path.join(out_dir, "preprocessed_model_results.csv")
    
    full_list = [res_vgg, res_res50]
    
    if os.path.exists(dense_path):
        df_d = pd.read_csv(dense_path)
        d_prep = df_d[df_d["Pipeline"].str.contains("With Preprocessing")].iloc[0].to_dict()
        d_prep["Model"] = "DenseNet-121"
        del d_prep["Pipeline"]
        full_list.append(d_prep)
        
    if os.path.exists(rf_path):
        df_rf = pd.read_csv(rf_path)
        rf_row = df_rf[df_rf["Model"].str.contains("Random_Forest")].iloc[0].to_dict()
        rf_row["Model"] = "Random Forest (ML)"
        full_list.append(rf_row)
        
    comp_df = pd.DataFrame(full_list)
    comp_df.to_csv(os.path.join(out_dir, "vgg_resnet_densenet_comparison.csv"), index=False)
    
    print("\n" + "="*80)
    print("ALL ARCHITECTURES EVALUATION COMPARISON (WITH PREPROCESSING):")
    print("="*80)
    print(comp_df.to_string(index=False))
