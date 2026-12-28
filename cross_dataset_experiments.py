import os, time
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

SEED = 42
np.random.seed(SEED)

mont_dir = r"C:\Users\ICSN\.cache\kagglehub\datasets\raddar\tuberculosis-chest-xrays-montgomery\versions\1"
shen_dir = r"C:\Users\ICSN\.cache\kagglehub\datasets\raddar\tuberculosis-chest-xrays-shenzhen\versions\1"
out_dir = r"c:\Users\ICSN\OneDrive\Desktop\ml360\benchmark_output"
os.makedirs(out_dir, exist_ok=True)

def load_dataset_features(base_dir, csv_name, target_size=(64, 64)):
    df = pd.read_csv(os.path.join(base_dir, csv_name))
    df["label"] = df["findings"].apply(lambda x: 0 if str(x).strip().lower() == "normal" else 1)
    img_dir = os.path.join(base_dir, "images", "images")
    
    feats = []
    valid_labels = []
    for _, row in df.iterrows():
        p = os.path.join(img_dir, row["study_id"])
        raw = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if raw is None:
            continue
        # Approach A Preprocessing: Letterbox + CLAHE + Sharpening
        h, w = raw.shape
        scale = min(target_size[0] / h, target_size[1] / w)
        nh, nw = int(h * scale), int(w * scale)
        res = cv2.resize(raw, (nw, nh), interpolation=cv2.INTER_AREA)
        padded = np.zeros(target_size, dtype=np.uint8)
        top = (target_size[0] - nh) // 2
        left = (target_size[1] - nw) // 2
        padded[top:top+nh, left:left+nw] = res
        
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(padded)
        blur = cv2.GaussianBlur(clahe, (3, 3), 1.0)
        sharp = cv2.addWeighted(clahe, 1.4, blur, -0.4, 0)
        
        feats.append((sharp.flatten() / 255.0).astype(np.float32))
        valid_labels.append(row["label"])
        
    return np.array(feats), np.array(valid_labels)

print("Loading & preprocessing Montgomery (138) and Shenzhen (662)...")
t0 = time.time()
X_mont, y_mont = load_dataset_features(mont_dir, "montgomery_metadata.csv")
X_shen, y_shen = load_dataset_features(shen_dir, "shenzhen_metadata.csv")
print(f"Loaded Montgomery: {X_mont.shape} (TB: {y_mont.sum()}/{len(y_mont)})")
print(f"Loaded Shenzhen:   {X_shen.shape} (TB: {y_shen.sum()}/{len(y_shen)})")
print(f"Feature extraction completed in {time.time()-t0:.2f}s\n")

def evaluate_model(name, exp_name, clf, X_tr, y_tr, X_te, y_te):
    clf.fit(X_tr, y_tr)
    probs = clf.predict_proba(X_te)[:, 1]
    preds = (probs >= 0.5).astype(int)
    
    acc = accuracy_score(y_te, preds)
    prec = precision_score(y_te, preds, zero_division=0)
    rec = recall_score(y_te, preds, zero_division=0)
    f1 = f1_score(y_te, preds, zero_division=0)
    auc = roc_auc_score(y_te, probs)
    tn, fp, fn, tp = confusion_matrix(y_te, preds).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    return {
        "Experiment": exp_name,
        "Model": name,
        "Train_N": len(y_tr),
        "Test_N": len(y_te),
        "Accuracy": round(acc * 100, 2),
        "Precision": round(prec * 100, 2),
        "Recall_Sens": round(rec * 100, 2),
        "Specificity": round(spec * 100, 2),
        "F1_Score": round(f1, 4),
        "ROC_AUC": round(auc, 4),
        "TP/FP/TN/FN": f"{tp}/{fp}/{tn}/{fn}"
    }

results = []

# Experiment 1A: 100% Montgomery Train -> 100% Shenzhen Test
results.append(evaluate_model(
    "Random Forest", "1A: 100% Montgomery -> 100% Shenzhen",
    RandomForestClassifier(n_estimators=100, max_depth=6, random_state=SEED),
    X_mont, y_mont, X_shen, y_shen
))

# Experiment 1B: 100% Shenzhen Train -> 100% Montgomery Test
results.append(evaluate_model(
    "Random Forest", "1B: 100% Shenzhen -> 100% Montgomery",
    RandomForestClassifier(n_estimators=100, max_depth=6, random_state=SEED),
    X_shen, y_shen, X_mont, y_mont
))

# Split Montgomery 60/40 and Shenzhen 40/60 (stratified)
X_m60, X_m40, y_m60, y_m40 = train_test_split(X_mont, y_mont, test_size=0.40, random_state=SEED, stratify=y_mont)
X_s40, X_s60, y_s40, y_s60 = train_test_split(X_shen, y_shen, test_size=0.60, random_state=SEED, stratify=y_shen)

X_tr_mix1 = np.vstack([X_m60, X_s40])
y_tr_mix1 = np.concatenate([y_m60, y_s40])
X_te_mix1 = np.vstack([X_m40, X_s60])
y_te_mix1 = np.concatenate([y_m40, y_s60])

# Experiment 2A: Train (60% Mont + 40% Shen) -> Test (40% Mont + 60% Shen)
results.append(evaluate_model(
    "Random Forest", "2A: Train(60% Mont + 40% Shen) -> Test(40% Mont + 60% Shen)",
    RandomForestClassifier(n_estimators=100, max_depth=6, random_state=SEED),
    X_tr_mix1, y_tr_mix1, X_te_mix1, y_te_mix1
))

# Experiment 2B: Train (40% Mont + 60% Shen) -> Test (60% Mont + 40% Shen)
results.append(evaluate_model(
    "Random Forest", "2B: Train(40% Mont + 60% Shen) -> Test(60% Mont + 40% Shen)",
    RandomForestClassifier(n_estimators=100, max_depth=6, random_state=SEED),
    X_te_mix1, y_te_mix1, X_tr_mix1, y_tr_mix1
))

res_df = pd.DataFrame(results)
out_csv = os.path.join(out_dir, "cross_dataset_montgomery_shenzhen_results.csv")
res_df.to_csv(out_csv, index=False)

print("="*95)
print("CROSS-DATASET & MIXED-DATASET BENCHMARK (MONTGOMERY & SHENZHEN)")
print("="*95)
print(res_df.to_string(index=False))
