import os, time
import cv2
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

SEED = 42
data_dir = r"C:\Users\ICSN\.cache\kagglehub\datasets\raddar\tuberculosis-chest-xrays-montgomery\versions\1"
csv_path = os.path.join(data_dir, "montgomery_metadata.csv")
img_dir = os.path.join(data_dir, "images", "images")
out_dir = r"c:\Users\ICSN\OneDrive\Desktop\ml360\benchmark_output"
os.makedirs(out_dir, exist_ok=True)

df = pd.read_csv(csv_path)
df["label"] = df["findings"].apply(lambda x: 0 if str(x).strip().lower() == "normal" else 1)

# ==============================================================================
# 1. ADVANCED PREPROCESSING PIPELINE
# ==============================================================================
def advanced_preprocess_cxr(img_raw, target_size=(256, 256)):
    """
    Step 1: Letterbox padding to preserve aspect ratio without anatomical distortion
    Step 2: Median Blur denoising (removes impulse sensor grain)
    Step 3: CLAHE (Contrast-Limited Adaptive Histogram Equalization)
    Step 4: High-Frequency Unsharp Mask (reveals apical cavities and fine reticular lines)
    """
    # 1. Letterbox resize
    h, w = img_raw.shape
    scale = min(target_size[0] / h, target_size[1] / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img_raw, (nw, nh), interpolation=cv2.INTER_AREA)
    
    padded = np.zeros(target_size, dtype=np.uint8)
    top = (target_size[0] - nh) // 2
    left = (target_size[1] - nw) // 2
    padded[top:top+nh, left:left+nw] = resized
    
    # 2. Denoising
    denoised = cv2.medianBlur(padded, 3)
    
    # 3. CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    
    # 4. Unsharp Masking
    gaussian = cv2.GaussianBlur(enhanced, (5, 5), 1.0)
    sharpened = cv2.addWeighted(enhanced, 1.4, gaussian, -0.4, 0)
    
    return sharpened

# ==============================================================================
# 2. FEATURE ENGINEERING (Domain-Specific CXR Radiomics)
# ==============================================================================
def extract_radiomic_features(img_prep):
    feats = []
    
    # A. Global First-Order Intensity Statistics (Intensity & Spread)
    pixels = img_prep[img_prep > 5].astype(np.float64) # exclude padding
    if len(pixels) == 0:
        pixels = img_prep.ravel().astype(np.float64)
    
    mean_val = np.mean(pixels)
    std_val = np.std(pixels)
    skew_val = skew(pixels)
    kurt_val = kurtosis(pixels)
    p25, p50, p75 = np.percentile(pixels, [25, 50, 75])
    iqr = p75 - p25
    feats.extend([mean_val, std_val, skew_val, kurt_val, p25, p50, p75, iqr])
    
    # B. Texture Features: GLCM (Gray-Level Co-occurrence Matrix)
    # Quantize to 32 levels for fast, robust texture co-occurrence
    img_quant = (img_prep // 8).astype(np.uint8)
    glcm = graycomatrix(img_quant, distances=[1, 3], angles=[0, np.pi/4, np.pi/2], levels=32, symmetric=True, normed=True)
    
    contrast = np.mean(graycoprops(glcm, 'contrast'))
    dissimilarity = np.mean(graycoprops(glcm, 'dissimilarity'))
    homogeneity = np.mean(graycoprops(glcm, 'homogeneity'))
    energy = np.mean(graycoprops(glcm, 'energy'))
    correlation = np.mean(graycoprops(glcm, 'correlation'))
    feats.extend([contrast, dissimilarity, homogeneity, energy, correlation])
    
    # C. Micro-texture: Local Binary Patterns (LBP)
    lbp = local_binary_pattern(img_prep, P=8, R=1, method='uniform')
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)
    feats.extend(lbp_hist.tolist())
    
    # D. Regional Lung Zone Partitioning (Apical / Upper vs. Mid vs. Lower zones)
    # TB has high predilection for Upper Lobe (Apical zones)
    h, w = img_prep.shape
    upper_zone = img_prep[:h//3, :]
    mid_zone   = img_prep[h//3:2*h//3, :]
    lower_zone = img_prep[2*h//3:, :]
    
    for zone in [upper_zone, mid_zone, lower_zone]:
        z_pix = zone[zone > 5].astype(np.float64)
        if len(z_pix) == 0: z_pix = zone.ravel().astype(np.float64)
        feats.extend([np.mean(z_pix), np.std(z_pix)])
        
    # E. High-frequency Gradient & Edge Energy (Sobel)
    gx = cv2.Sobel(img_prep, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_prep, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    feats.extend([np.mean(mag), np.std(mag)])
    
    return np.array(feats, dtype=np.float32)

print("Running End-to-End Preprocessing & Feature Engineering across all 138 images...")
t0 = time.time()
X_list = []
y = df["label"].values

for idx, row in df.iterrows():
    fpath = os.path.join(img_dir, row["study_id"])
    raw_img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
    prep_img = advanced_preprocess_cxr(raw_img, target_size=(256, 256))
    feats = extract_radiomic_features(prep_img)
    X_list.append(feats)

X = np.array(X_list)
print(f"Features extracted: {X.shape[1]} engineered features per image across {X.shape[0]} images in {time.time()-t0:.2f}s")

# Identical Stratified 80/20 train/test split (SEED=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)

# Standardize engineered features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "Logistic_Regression (L2)": LogisticRegression(C=0.5, max_iter=500, random_state=SEED),
    "Random_Forest (n_trees=150)": RandomForestClassifier(n_estimators=150, max_depth=5, random_state=SEED),
    "Gradient_Boosting (GBM)": GradientBoostingClassifier(n_estimators=80, learning_rate=0.05, max_depth=3, random_state=SEED)
}

results = []
for name, clf in models.items():
    clf.fit(X_train_scaled, y_train)
    probs = clf.predict_proba(X_test_scaled)[:, 1]
    preds = clf.predict(X_test_scaled)
    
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
res_df.to_csv(os.path.join(out_dir, "preprocessed_engineered_results.csv"), index=False)
print("\n" + "="*80)
print("PREPROCESSED + FEATURE-ENGINEERED PIPELINE RESULTS:")
print("="*80)
print(res_df.to_string(index=False))
