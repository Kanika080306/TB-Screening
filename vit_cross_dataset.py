import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

OUT_DIR = r"c:\Users\ICSN\OneDrive\Desktop\ml360\benchmark_output"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensor_batch(imgs_uint8):
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
    x = imgs_uint8.astype(np.float32) / 255.0
    x3 = np.repeat(x[:, np.newaxis, :, :], 3, axis=1)
    x3 = (x3 - mean) / std
    return torch.from_numpy(x3)


@torch.no_grad()
def extract_features(images, arch_name, batch_size=16):
    if arch_name == "vit_b_16":
        m = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        m.heads = nn.Identity()
    elif arch_name == "swin_t":
        m = models.swin_t(weights=models.Swin_T_Weights.DEFAULT)
        m.head = nn.Identity()
    else:
        raise ValueError(arch_name)
    m = m.to(DEVICE).eval()
    feats = []
    n = len(images)
    for i in range(0, n, batch_size):
        batch = to_tensor_batch(images[i : i + batch_size]).to(DEVICE)
        feats.append(m(batch).cpu().numpy())
    return np.vstack(feats).astype(np.float32)


def get_or_extract(arch_name, mont_imgs, shen_imgs):
    cache_p = os.path.join(OUT_DIR, f"{arch_name}_feats_cache.npz")
    if os.path.exists(cache_p):
        d = np.load(cache_p)
        print(f"Loaded cached {arch_name}: Mont={d['mont_f'].shape}, Shen={d['shen_f'].shape}", flush=True)
        return d["mont_f"], d["shen_f"]
    print(f"Extracting {arch_name} features (device={DEVICE})...", flush=True)
    t0 = time.time()
    mont_f = extract_features(mont_imgs, arch_name)
    shen_f = extract_features(shen_imgs, arch_name)
    np.savez_compressed(cache_p, mont_f=mont_f, shen_f=shen_f)
    print(f"Done {arch_name}: Mont={mont_f.shape}, Shen={shen_f.shape} in {time.time()-t0:.1f}s", flush=True)
    return mont_f, shen_f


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


def scale_features(X_tr, X_te, mode):
    if mode == "source_only":
        sc = StandardScaler()
        return sc.fit_transform(X_tr), sc.transform(X_te)
    sc_tr, sc_te = StandardScaler(), StandardScaler()
    return sc_tr.fit_transform(X_tr), sc_te.fit_transform(X_te)


def run_suite(X_tr, y_tr, X_te, y_te, feat_label, mode):
    X_tr_s, X_te_s = scale_features(X_tr, X_te, mode)
    n_comp = min(64, X_tr_s.shape[0] - 1, X_tr_s.shape[1])
    pca = PCA(n_components=n_comp, random_state=SEED)
    X_tr_p = pca.fit_transform(X_tr_s)
    X_te_p = pca.transform(X_te_s)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []

    lr_grid = GridSearchCV(
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        param_grid={"C": [0.001, 0.005, 0.01, 0.05, 0.1, 0.5]},
        scoring="roc_auc",
        cv=cv,
    )
    lr_grid.fit(X_tr_s, y_tr)
    lr_probs = lr_grid.predict_proba(X_te_s)[:, 1]
    rows.append({
        "Features": feat_label,
        "Alignment": mode,
        "Model": f"Tuned LogReg (C={lr_grid.best_params_['C']})",
        "Src_CV_AUC": round(lr_grid.best_score_, 4),
        **compute_metrics(y_te, lr_probs),
    })

    lr_pca_grid = GridSearchCV(
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        param_grid={"C": [0.005, 0.01, 0.05, 0.1, 0.5]},
        scoring="roc_auc",
        cv=cv,
    )
    lr_pca_grid.fit(X_tr_p, y_tr)
    lr_pca_probs = lr_pca_grid.predict_proba(X_te_p)[:, 1]
    rows.append({
        "Features": feat_label,
        "Alignment": mode,
        "Model": f"PCA({n_comp}) + LogReg (C={lr_pca_grid.best_params_['C']})",
        "Src_CV_AUC": round(lr_pca_grid.best_score_, 4),
        **compute_metrics(y_te, lr_pca_probs),
    })

    X_tr_n, X_te_n = normalize(X_tr_s), normalize(X_te_s)
    svm_grid = GridSearchCV(
        SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
        param_grid={"C": [0.5, 1.0, 2.0, 5.0], "gamma": ["scale", 0.001, 0.01]},
        scoring="roc_auc",
        cv=cv,
    )
    svm_grid.fit(X_tr_n, y_tr)
    svm_scores = svm_grid.decision_function(X_te_n)
    svm_probs = 1.0 / (1.0 + np.exp(-svm_scores))
    rows.append({
        "Features": feat_label,
        "Alignment": mode,
        "Model": f"Tuned SVM-RBF (C={svm_grid.best_params_['C']})",
        "Src_CV_AUC": round(svm_grid.best_score_, 4),
        **compute_metrics(y_te, svm_probs),
    })

    mlp = MLPClassifier(hidden_layer_sizes=(128,), alpha=2.0, max_iter=500, random_state=SEED)
    mlp.fit(X_tr_p, y_tr)
    mlp_probs = mlp.predict_proba(X_te_p)[:, 1]
    rows.append({
        "Features": feat_label,
        "Alignment": mode,
        "Model": f"PCA({n_comp}) + MLP(128)",
        "Src_CV_AUC": np.nan,
        **compute_metrics(y_te, mlp_probs),
    })

    ens_probs = 0.30 * lr_probs + 0.25 * lr_pca_probs + 0.25 * svm_probs + 0.20 * mlp_probs
    rows.append({
        "Features": feat_label,
        "Alignment": mode,
        "Model": "Ensemble (LR+PCA-LR+SVM+MLP)",
        "Src_CV_AUC": np.nan,
        **compute_metrics(y_te, ens_probs),
    })
    return rows


def main():
    data = np.load(os.path.join(OUT_DIR, "prep224_domain_inv_cache.npz"))
    mont_imgs, mont_y = data["mont_imgs"], data["mont_y"]
    shen_imgs, shen_y = data["shen_imgs"], data["shen_y"]

    mont_vit, shen_vit = get_or_extract("vit_b_16", mont_imgs, shen_imgs)
    mont_swin, shen_swin = get_or_extract("swin_t", mont_imgs, shen_imgs)

    dn = np.load(os.path.join(OUT_DIR, "densenet121_feats_cache.npz"))
    rn = np.load(os.path.join(OUT_DIR, "resnet50_feats_cache.npz"))
    mont_dn, shen_dn = dn["mont_f"], dn["shen_f"]
    mont_rn, shen_rn = rn["mont_f"], rn["shen_f"]

    feature_sets = [
        ("ViT-B/16 (768d)", mont_vit, shen_vit),
        ("Swin-T (768d)", mont_swin, shen_swin),
        ("ViT + Swin (1536d)", np.hstack([mont_vit, mont_swin]), np.hstack([shen_vit, shen_swin])),
        (
            "ViT+Swin+DenseNet+ResNet (4608d)",
            np.hstack([mont_vit, mont_swin, mont_dn, mont_rn]),
            np.hstack([shen_vit, shen_swin, shen_dn, shen_rn]),
        ),
    ]

    all_rows = []
    for feat_label, X_tr, X_te in feature_sets:
        for mode in ["source_only", "domain_align_zscore"]:
            all_rows.extend(run_suite(X_tr, mont_y, X_te, shen_y, feat_label, mode))

    res_df = pd.DataFrame(all_rows).sort_values(
        by=["Accuracy", "ROC_AUC"], ascending=[False, False]
    )
    out_csv = os.path.join(OUT_DIR, "vit_swin_montgomery_to_shenzhen_results.csv")
    res_df.to_csv(out_csv, index=False)

    print("\n" + "=" * 115, flush=True)
    print("TOP 12 TRANSFORMER / ViT RESULTS: 100% MONTGOMERY (138) -> 100% SHENZHEN (662)", flush=True)
    print("=" * 115, flush=True)
    print(res_df.head(12).to_string(index=False), flush=True)
    print(f"\nSaved all {len(res_df)} rows to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
