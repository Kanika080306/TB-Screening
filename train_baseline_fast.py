import os, time
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

SEED = 42
data_dir = r"C:\Users\ICSN\.cache\kagglehub\datasets\raddar\tuberculosis-chest-xrays-montgomery\versions\1"
csv_path = os.path.join(data_dir, "montgomery_metadata.csv")
img_dir = os.path.join(data_dir, "images", "images")
out_dir = r"c:\Users\ICSN\OneDrive\Desktop\ml360\benchmark_output"
os.makedirs(out_dir, exist_ok=True)

df = pd.read_csv(csv_path)
df["label"] = df["findings"].apply(lambda x: 0 if str(x).strip().lower() == "normal" else 1)

print(f"Total samples: {len(df)} (Normal: {(df['label']==0).sum()}, TB: {(df['label']==1).sum()})")
print("Extracting compact raw features (direct resize to 64x64, pixel intensities + basic stats)...")

t0 = time.time()
X_raw = []
y = df["label"].values

for _, row in df.iterrows():
    fpath = os.path.join(img_dir, row["study_id"])
    img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
    # RAW (Without preprocessing): Direct stretch resize to 64x64
    resized = cv2.resize(img, (64, 64), interpolation=cv2.INTER_LINEAR)
    # Flattened raw pixel vector normalized [0, 1]
    raw_feats = (resized.flatten() / 255.0).astype(np.float32)
    X_raw.append(raw_feats)

X_raw = np.array(X_raw)
print(f"Feature matrix shape: {X_raw.shape} extracted in {time.time()-t0:.2f}s")

# Stratified 80/20 train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.20, random_state=SEED, stratify=y
)

print(f"Train size: {len(y_train)} (Normal: {(y_train==0).sum()}, TB: {(y_train==1).sum()})")
print(f"Test size:  {len(y_test)} (Normal: {(y_test==0).sum()}, TB: {(y_test==1).sum()})")

models = {
    "Logistic_Regression (L2)": LogisticRegression(C=0.1, max_iter=500, random_state=SEED),
    "Random_Forest (n_trees=100)": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=SEED)
}

results = []
for name, clf in models.items():
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_test)[:, 1]
    preds = clf.predict(X_test)
    
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    auc = roc_auc_score(y_test, probs)
    cm = confusion_matrix(y_test, preds)
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall_Sensitivity": round(rec, 4),
        "Specificity": round(spec, 4),
        "F1_Score": round(f1, 4),
        "ROC_AUC": round(auc, 4),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn
    })

res_df = pd.DataFrame(results)
res_df.to_csv(os.path.join(out_dir, "raw_baseline_compact_results.csv"), index=False)
print("\n" + "="*70)
print("BASELINE EVALUATION RESULTS (WITHOUT PREPROCESSING):")
print("="*70)
print(res_df.to_string(index=False))
