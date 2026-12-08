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

def preprocess_cxr(img_gray, target_size=(64, 64)):
    """
    TARGETED PREPROCESSING PIPELINE:
    1. Aspect-Preserving Letterbox Padding (Eliminates anatomical distortion)
    2. CLAHE (Contrast-Limited Adaptive Histogram Equalization, reveals faint apical lesions)
    3. Unsharp Masking (Enhances cavity margins and fine infiltrate edges)
    """
    h, w = img_gray.shape
    scale = min(target_size[0] / h, target_size[1] / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img_gray, (nw, nh), interpolation=cv2.INTER_AREA)
    
    padded = np.zeros(target_size, dtype=np.uint8)
    top = (target_size[0] - nh) // 2
    left = (target_size[1] - nw) // 2
    padded[top:top+nh, left:left+nw] = resized
    
    # 2. CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(padded)
    
    # 3. Mild Unsharp Masking
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 1.0)
    sharpened = cv2.addWeighted(enhanced, 1.4, blurred, -0.4, 0)
    
    return sharpened

def compute_iqa(img_gray):
    # Entropy
    hist, _ = np.histogram(img_gray.ravel(), bins=256, range=(0, 256), density=True)
    hist = hist[hist > 0]
    entropy = -np.sum(hist * np.log2(hist))
    
    # Spatial Frequency
    rd = np.diff(img_gray.astype(np.float64), axis=0)
    cd = np.diff(img_gray.astype(np.float64), axis=1)
    sf = np.sqrt(np.mean(rd**2) + np.mean(cd**2))
    
    # EME Local Contrast
    k = 8
    h, w = img_gray.shape
    bh, bw = max(1, h // k), max(1, w // k)
    eme = 0.0
    valid = 0
    for i in range(k):
        for j in range(k):
            block = img_gray[i*bh:(i+1)*bh, j*bw:(j+1)*bw]
            if block.size == 0: continue
            bmin, bmax = float(np.min(block)), float(np.max(block))
            if bmin > 0:
                eme += 20 * np.log((bmax + 1e-5) / (bmin + 1e-5))
                valid += 1
    eme = (eme / valid) if valid > 0 else 0.0
    return entropy, sf, eme

print("Extracting Preprocessed Features & IQA Metrics across 138 images...")
t0 = time.time()
X_prep = []
iqa_records = []
y = df["label"].values

for idx, row in df.iterrows():
    fpath = os.path.join(img_dir, row["study_id"])
    raw_img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
    prep_img = preprocess_cxr(raw_img, target_size=(64, 64))
    
    # Quality metrics
    ent, sf, eme = compute_iqa(prep_img)
    iqa_records.append({"Entropy": ent, "Spatial_Frequency": sf, "EME_Contrast": eme})
    
    # Features (flattened normalized [0, 1])
    feats = (prep_img.flatten() / 255.0).astype(np.float32)
    X_prep.append(feats)

X_prep = np.array(X_prep)
iqa_df = pd.DataFrame(iqa_records)
print(f"Extraction completed in {time.time()-t0:.2f}s")

# Save IQA preprocessed summary
iqa_summary = iqa_df.mean()
print("\n--- PREPROCESSED IMAGE QUALITY METRICS ---")
print(iqa_summary.to_string())

# Identical 80/20 train/test split using same random_state=42
X_train, X_test, y_train, y_test = train_test_split(
    X_prep, y, test_size=0.20, random_state=SEED, stratify=y
)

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
res_df.to_csv(os.path.join(out_dir, "preprocessed_model_results.csv"), index=False)
print("\n" + "="*70)
print("EVALUATION RESULTS (WITH PREPROCESSING):")
print("="*70)
print(res_df.to_string(index=False))
