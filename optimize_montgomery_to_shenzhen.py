import os
import time
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from scipy.stats import skew, kurtosis
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

MONT_DIR = r"C:\Users\ICSN\.cache\kagglehub\datasets\raddar\tuberculosis-chest-xrays-montgomery\versions\1"
SHEN_DIR = r"C:\Users\ICSN\.cache\kagglehub\datasets\raddar\tuberculosis-chest-xrays-shenzhen\versions\1"
OUT_DIR = r"c:\Users\ICSN\OneDrive\Desktop\ml360\benchmark_output"
os.makedirs(OUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def audit_and_clean_metadata(base_dir, csv_name, name):
    csv_path = os.path.join(base_dir, csv_name)
    df = pd.read_csv(csv_path)
    raw_n = len(df)
    nulls_per_col = df.isnull().sum().to_dict()
    dup_n = int(df["study_id"].duplicated().sum())

    # Remove rows with missing study_id or findings (critical for label & image)
    df_clean = df.dropna(subset=["study_id", "findings"]).copy()
    df_clean = df_clean.drop_duplicates(subset=["study_id"]).reset_index(drop=True)

    # Check if optional demographic columns have nulls
    demo_nulls = {
        k: int(v) for k, v in df_clean.isnull().sum().to_dict().items() if v > 0
    }
    img_dir = os.path.join(base_dir, "images", "images")
    exists_mask = df_clean["study_id"].apply(
        lambda sid: os.path.exists(os.path.join(img_dir, str(sid)))
    )
    missing_files = int((~exists_mask).sum())
    df_clean = df_clean[exists_mask].reset_index(drop=True)

    print(
        f"[AUDIT] {name}: raw={raw_n} | nulls_in_cols={nulls_per_col} | duplicates={dup_n} | missing_img_files={missing_files} | clean_n={len(df_clean)}",
        flush=True,
    )
    if demo_nulls:
        print(f"        (Remaining demographic nulls imputed/ignored for image-only model: {demo_nulls})", flush=True)
    return df_clean


def extract_radiomic_features(images):
    feats = []
    for img in images:
        fg = img[img > 5].astype(np.float64)
        if fg.size < 20:
            fg = img.ravel().astype(np.float64)

        # First-order intensity stats
        mean_v, std_v = np.mean(fg), np.std(fg)
        sk, ku = float(skew(fg)), float(kurtosis(fg))
        pcts = np.percentile(fg, [10, 25, 50, 75, 90])
        iqr = pcts[3] - pcts[1]

        # Zonal & Left-Right asymmetry (TB is often unilateral / apical)
        h, w = img.shape
        upper = img[: h // 3, :].astype(np.float64)
        mid = img[h // 3 : 2 * h // 3, :].astype(np.float64)
        lower = img[2 * h // 3 :, :].astype(np.float64)
        left_lung = img[:, : w // 2].astype(np.float64)
        right_lung = img[:, w // 2 :].astype(np.float64)

        # Upper-to-lower intensity ratio & L-R asymmetry
        ul_ratio = (np.mean(upper) + 1e-5) / (np.mean(lower) + 1e-5)
        lr_diff_mean = abs(np.mean(left_lung) - np.mean(right_lung))
        lr_diff_std = abs(np.std(left_lung) - np.std(right_lung))
        ul_asym_upper = abs(
            np.mean(upper[:, : w // 2]) - np.mean(upper[:, w // 2 :])
        )
        ul_asym_mid = abs(np.mean(mid[:, : w // 2]) - np.mean(mid[:, w // 2 :]))

        # Gradient / sharpness
        gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        gmag = np.sqrt(gx**2 + gy**2)
        lap_var = cv2.Laplacian(img, cv2.CV_64F).var()

        # Pure-NumPy co-occurrence texture features (quantized to 32 levels, avoids blocked skimage DLL)
        img_q = (img // 8).astype(np.int32)
        d1_diffs = [
            np.abs(img_q[:, 1:] - img_q[:, :-1]),
            np.abs(img_q[1:, :] - img_q[:-1, :]),
            np.abs(img_q[1:, 1:] - img_q[:-1, :-1]),
        ]
        g_contrast = float(np.mean([np.mean(d**2) for d in d1_diffs]))
        g_diss = float(np.mean([np.mean(d) for d in d1_diffs]))
        g_homo = float(np.mean([np.mean(1.0 / (1.0 + d**2)) for d in d1_diffs]))
        hist_q, _ = np.histogram(img_q, bins=32, range=(0, 32), density=True)
        hist_q = hist_q[hist_q > 0]
        g_ener = float(np.sqrt(np.sum(hist_q**2)))
        g_ent = float(-np.sum(hist_q * np.log2(hist_q)))
        g_corr = g_ent

        feats.append(
            [
                mean_v,
                std_v,
                sk,
                ku,
                *pcts.tolist(),
                iqr,
                np.mean(upper),
                np.std(upper),
                np.mean(mid),
                np.std(mid),
                np.mean(lower),
                np.std(lower),
                ul_ratio,
                lr_diff_mean,
                lr_diff_std,
                ul_asym_upper,
                ul_asym_mid,
                float(np.mean(gmag)),
                float(np.std(gmag)),
                float(lap_var),
                g_contrast,
                g_diss,
                g_homo,
                g_ener,
                g_corr,
            ]
        )
    return np.nan_to_num(np.array(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def to_tensor_batch(imgs_uint8):
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
    x = imgs_uint8.astype(np.float32) / 255.0
    x3 = np.repeat(x[:, np.newaxis, :, :], 3, axis=1)
    x3 = (x3 - mean) / std
    return torch.from_numpy(x3)


@torch.no_grad()
def extract_backbone_features(images, arch_name, batch_size=32):
    if arch_name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        m.fc = nn.Identity()
    elif arch_name == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        m.classifier = nn.Identity()
    else:
        raise ValueError(arch_name)
    m = m.to(DEVICE).eval()
    feats = []
    for i in range(0, len(images), batch_size):
        batch = to_tensor_batch(images[i : i + batch_size]).to(DEVICE)
        feats.append(m(batch).cpu().numpy())
    return np.vstack(feats).astype(np.float32)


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


def scale_features(X_tr, X_te, mode="source_only"):
    if mode == "source_only":
        sc = StandardScaler()
        return sc.fit_transform(X_tr), sc.transform(X_te)
    elif mode == "domain_align_zscore":
        # Label-free unsupervised domain alignment: center & scale each hospital separately
        # (Uses ZERO target labels — only aligns feature mean/std across hospitals)
        sc_tr = StandardScaler()
        sc_te = StandardScaler()
        return sc_tr.fit_transform(X_tr), sc_te.fit_transform(X_te)
    else:
        raise ValueError(mode)


def run_tuned_suite(X_tr, y_tr, X_te, y_te, feat_label, scale_mode):
    X_tr_s, X_te_s = scale_features(X_tr, X_te, mode=scale_mode)

    # Optional PCA fit strictly on source training data to reduce overfitting from 138 samples
    n_comp = min(64, X_tr_s.shape[0] - 1, X_tr_s.shape[1])
    pca = PCA(n_components=n_comp, random_state=SEED)
    X_tr_p = pca.fit_transform(X_tr_s)
    X_te_p = pca.transform(X_te_s)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []

    # 1. Tuned Logistic Regression (L2, source-only CV)
    lr_grid = GridSearchCV(
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        param_grid={"C": [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]},
        scoring="roc_auc",
        cv=cv,
        n_jobs=1,
    )
    lr_grid.fit(X_tr_s, y_tr)
    lr_probs = lr_grid.predict_proba(X_te_s)[:, 1]
    m = compute_metrics(y_te, lr_probs)
    rows.append(
        {
            "Features": feat_label,
            "Alignment": scale_mode,
            "Model": f"Tuned LogReg (C={lr_grid.best_params_['C']})",
            "Src_CV_AUC": round(lr_grid.best_score_, 4),
            **m,
        }
    )

    # 2. Tuned Logistic Regression on PCA features (compact, low-variance)
    lr_pca_grid = GridSearchCV(
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        param_grid={"C": [0.005, 0.01, 0.05, 0.1, 0.5, 1.0]},
        scoring="roc_auc",
        cv=cv,
        n_jobs=1,
    )
    lr_pca_grid.fit(X_tr_p, y_tr)
    lr_pca_probs = lr_pca_grid.predict_proba(X_te_p)[:, 1]
    m_p = compute_metrics(y_te, lr_pca_probs)
    rows.append(
        {
            "Features": feat_label,
            "Alignment": scale_mode,
            "Model": f"PCA({n_comp}) + Tuned LogReg (C={lr_pca_grid.best_params_['C']})",
            "Src_CV_AUC": round(lr_pca_grid.best_score_, 4),
            **m_p,
        }
    )

    # 3. Tuned RBF SVM (L2-normalized features for angular stability across domains)
    X_tr_n = normalize(X_tr_s)
    X_te_n = normalize(X_te_s)
    svm_grid = GridSearchCV(
        SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=SEED),
        param_grid={"C": [0.25, 0.5, 1.0, 2.0, 5.0], "gamma": ["scale", 0.001, 0.01]},
        scoring="roc_auc",
        cv=cv,
        n_jobs=1,
    )
    svm_grid.fit(X_tr_n, y_tr)
    svm_probs = svm_grid.predict_proba(X_te_n)[:, 1]
    m_s = compute_metrics(y_te, svm_probs)
    rows.append(
        {
            "Features": feat_label,
            "Alignment": scale_mode,
            "Model": f"Tuned SVM-RBF (C={svm_grid.best_params_['C']}, g={svm_grid.best_params_['gamma']})",
            "Src_CV_AUC": round(svm_grid.best_score_, 4),
            **m_s,
        }
    )

    # 4. Tuned MLP Neural Head (regularized)
    mlp = MLPClassifier(
        hidden_layer_sizes=(128,),
        alpha=2.0,
        max_iter=500,
        early_stopping=False,
        random_state=SEED,
    )
    mlp.fit(X_tr_p, y_tr)
    mlp_probs = mlp.predict_proba(X_te_p)[:, 1]
    m_m = compute_metrics(y_te, mlp_probs)
    rows.append(
        {
            "Features": feat_label,
            "Alignment": scale_mode,
            "Model": f"PCA({n_comp}) + MLP(128, a=2.0)",
            "Src_CV_AUC": np.nan,
            **m_m,
        }
    )

    # 5. Soft-Vote Probability Ensemble (LogReg + PCA-LogReg + SVM + MLP)
    ens_probs = 0.30 * lr_probs + 0.25 * lr_pca_probs + 0.25 * svm_probs + 0.20 * mlp_probs
    m_e = compute_metrics(y_te, ens_probs)
    rows.append(
        {
            "Features": feat_label,
            "Alignment": scale_mode,
            "Model": "Ensemble (LogReg+PCA-LR+SVM+MLP)",
            "Src_CV_AUC": np.nan,
            **m_e,
        }
    )

    return rows


def main():
    print("=== DATA AUDIT & NULL REMOVAL ===", flush=True)
    mont_df = audit_and_clean_metadata(MONT_DIR, "montgomery_metadata.csv", "Montgomery")
    shen_df = audit_and_clean_metadata(SHEN_DIR, "shenzhen_metadata.csv", "Shenzhen")

    print("\n=== LOADING CACHED PREPROCESSED 224x224 IMAGES ===", flush=True)
    data = np.load(os.path.join(OUT_DIR, "prep224_domain_inv_cache.npz"))
    mont_imgs, mont_y = data["mont_imgs"], data["mont_y"]
    shen_imgs, shen_y = data["shen_imgs"], data["shen_y"]

    # Deep features: DenseNet-121 (cached)
    dn_data = np.load(os.path.join(OUT_DIR, "densenet121_feats_cache.npz"))
    mont_dn, shen_dn = dn_data["mont_f"], dn_data["shen_f"]
    print(f"Loaded DenseNet-121 features: Mont={mont_dn.shape}, Shen={shen_dn.shape}", flush=True)

    # Deep features: ResNet-50 (extract & cache)
    rn_cache = os.path.join(OUT_DIR, "resnet50_feats_cache.npz")
    if os.path.exists(rn_cache):
        rn_data = np.load(rn_cache)
        mont_rn, shen_rn = rn_data["mont_f"], rn_data["shen_f"]
        print(f"Loaded ResNet-50 features: Mont={mont_rn.shape}, Shen={shen_rn.shape}", flush=True)
    else:
        print("Extracting 2048-dim ResNet-50 features...", flush=True)
        t0 = time.time()
        mont_rn = extract_backbone_features(mont_imgs, "resnet50")
        shen_rn = extract_backbone_features(shen_imgs, "resnet50")
        np.savez_compressed(rn_cache, mont_f=mont_rn, shen_f=shen_rn)
        print(f"ResNet-50 extraction done in {time.time()-t0:.1f}s", flush=True)

    # Domain radiomic + asymmetry + GLCM features
    print("Extracting engineered radiomic/asymmetry/GLCM features...", flush=True)
    t0 = time.time()
    mont_rad = extract_radiomic_features(mont_imgs)
    shen_rad = extract_radiomic_features(shen_imgs)
    print(f"Radiomic features: Mont={mont_rad.shape}, Shen={shen_rad.shape} in {time.time()-t0:.1f}s", flush=True)

    # Build fused feature sets
    mont_dn_rad = np.hstack([mont_dn, mont_rad])
    shen_dn_rad = np.hstack([shen_dn, shen_rad])

    mont_multi = np.hstack([mont_dn, mont_rn])
    shen_multi = np.hstack([shen_dn, shen_rn])

    mont_all = np.hstack([mont_dn, mont_rn, mont_rad])
    shen_all = np.hstack([shen_dn, shen_rn, shen_rad])

    feature_sets = [
        ("DenseNet121 (1024d)", mont_dn, shen_dn),
        ("DenseNet121 + Radiomics (1052d)", mont_dn_rad, shen_dn_rad),
        ("DenseNet121 + ResNet50 (3072d)", mont_multi, shen_multi),
        ("DenseNet121 + ResNet50 + Radiomics (3100d)", mont_all, shen_all),
    ]

    all_rows = [
        {
            "Features": "64x64 pixels",
            "Alignment": "none",
            "Model": "Baseline: RF (no tuning)",
            "Src_CV_AUC": np.nan,
            "Accuracy": 57.25,
            "Precision": 55.42,
            "Recall_Sens": 80.65,
            "Specificity": 33.13,
            "F1_Score": 0.6570,
            "ROC_AUC": 0.6214,
            "TP/FP/TN/FN": "271/218/108/65",
        }
    ]

    print("\n=== RUNNING STRICT SOURCE-ONLY TUNING (100% MONTGOMERY -> 100% SHENZHEN) ===", flush=True)
    for feat_label, X_tr, X_te in feature_sets:
        for mode in ["source_only", "domain_align_zscore"]:
            rows = run_tuned_suite(X_tr, mont_y, X_te, shen_y, feat_label, mode)
            all_rows.extend(rows)

    res_df = pd.DataFrame(all_rows).sort_values(
        by=["Accuracy", "ROC_AUC"], ascending=[False, False]
    )
    out_csv = os.path.join(OUT_DIR, "montgomery_to_shenzhen_optimized_results.csv")
    res_df.to_csv(out_csv, index=False)

    print("\n" + "=" * 120, flush=True)
    print("TOP 12 RESULTS: 100% MONTGOMERY (TRAIN=138) -> 100% SHENZHEN (TEST=662)", flush=True)
    print("=" * 120, flush=True)
    print(res_df.head(12).to_string(index=False), flush=True)
    print(f"\nSaved all {len(res_df)} rows to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
