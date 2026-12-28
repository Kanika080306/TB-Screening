import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchxrayvision as xrv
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


def to_txv_tensor(imgs_uint8, flip=False):
    # torchxrayvision expects shape (N, 1, 224, 224) scaled to [-1024, 1024]
    arr = imgs_uint8.astype(np.float32)
    if flip:
        arr = arr[:, :, ::-1].copy()
    arr = xrv.datasets.normalize(arr, 255)
    return torch.from_numpy(arr[:, np.newaxis, :, :])


@torch.no_grad()
def extract_txv_features_and_preds(images, model, batch_size=32, tta=True):
    model.eval()
    all_feats = []
    all_preds = []
    for i in range(0, len(images), batch_size):
        batch_imgs = images[i : i + batch_size]
        x1 = to_txv_tensor(batch_imgs, flip=False).to(DEVICE)
        f1 = F.adaptive_avg_pool2d(F.relu(model.features(x1)), (1, 1)).flatten(1)
        p1 = model(x1)
        if tta:
            x2 = to_txv_tensor(batch_imgs, flip=True).to(DEVICE)
            f2 = F.adaptive_avg_pool2d(F.relu(model.features(x2)), (1, 1)).flatten(1)
            p2 = model(x2)
            f = 0.5 * (f1 + f2)
            p = 0.5 * (p1 + p2)
        else:
            f, p = f1, p1
        all_feats.append(f.cpu().numpy())
        all_preds.append(p.cpu().numpy())
    return np.vstack(all_feats).astype(np.float32), np.vstack(all_preds).astype(np.float32)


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
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []

    # 1. Tuned LogReg (full features)
    lr_grid = GridSearchCV(
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        param_grid={"C": [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]},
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

    # 2. Tuned SVM-RBF
    X_tr_n, X_te_n = normalize(X_tr_s), normalize(X_te_s)
    svm_grid = GridSearchCV(
        SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
        param_grid={"C": [0.25, 0.5, 1.0, 2.0, 5.0], "gamma": ["scale", 0.01, 0.1]},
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

    # 3. PCA + MLP (when dim > 32)
    n_comp = min(48, X_tr_s.shape[0] - 1, X_tr_s.shape[1])
    pca = PCA(n_components=n_comp, random_state=SEED)
    X_tr_p = pca.fit_transform(X_tr_s)
    X_te_p = pca.transform(X_te_s)
    mlp = MLPClassifier(hidden_layer_sizes=(64,), alpha=2.0, max_iter=500, random_state=SEED)
    mlp.fit(X_tr_p, y_tr)
    mlp_probs = mlp.predict_proba(X_te_p)[:, 1]
    rows.append({
        "Features": feat_label,
        "Alignment": mode,
        "Model": f"PCA({n_comp}) + MLP(64)",
        "Src_CV_AUC": np.nan,
        **compute_metrics(y_te, mlp_probs),
    })

    # 4. Soft-Vote Ensemble
    ens_probs = 0.45 * lr_probs + 0.35 * svm_probs + 0.20 * mlp_probs
    rows.append({
        "Features": feat_label,
        "Alignment": mode,
        "Model": "Ensemble (LR+SVM+MLP)",
        "Src_CV_AUC": np.nan,
        **compute_metrics(y_te, ens_probs),
    })
    return rows


def main():
    print("Loading cached preprocessed 224x224 images...", flush=True)
    data = np.load(os.path.join(OUT_DIR, "prep224_domain_inv_cache.npz"))
    mont_imgs, mont_y = data["mont_imgs"], data["mont_y"]
    shen_imgs, shen_y = data["shen_imgs"], data["shen_y"]

    cache_p = os.path.join(OUT_DIR, "txv_densenet121_all_cache.npz")
    if os.path.exists(cache_p):
        d = np.load(cache_p)
        mont_f, mont_p = d["mont_f"], d["mont_p"]
        shen_f, shen_p = d["shen_f"], d["shen_p"]
        print("Loaded cached TorchXRayVision features.", flush=True)
    else:
        print("Loading TorchXRayVision DenseNet-121 (densenet121-res224-all)...", flush=True)
        model = xrv.models.DenseNet(weights="densenet121-res224-all").to(DEVICE)
        t0 = time.time()
        print("Extracting Montgomery features + 18 pathology logits (with TTA flip)...", flush=True)
        mont_f, mont_p = extract_txv_features_and_preds(mont_imgs, model, tta=True)
        print("Extracting Shenzhen features + 18 pathology logits (with TTA flip)...", flush=True)
        shen_f, shen_p = extract_txv_features_and_preds(shen_imgs, model, tta=True)
        np.savez_compressed(cache_p, mont_f=mont_f, mont_p=mont_p, shen_f=shen_f, shen_p=shen_p)
        print(f"Extraction done in {time.time()-t0:.1f}s | Shapes: f={mont_f.shape}, p={mont_p.shape}", flush=True)

    feature_sets = [
        ("TXV 18 Pathology Logits", mont_p, shen_p),
        ("TXV 1024d Embeddings", mont_f, shen_f),
        ("TXV 1024d + 18 Logits (1042d)", np.hstack([mont_f, mont_p]), np.hstack([shen_f, shen_p])),
    ]

    all_rows = []
    for feat_label, X_tr, X_te in feature_sets:
        for mode in ["source_only", "domain_align_zscore"]:
            all_rows.extend(run_suite(X_tr, mont_y, X_te, shen_y, feat_label, mode))

    res_df = pd.DataFrame(all_rows).sort_values(
        by=["Accuracy", "ROC_AUC"], ascending=[False, False]
    )
    out_csv = os.path.join(OUT_DIR, "txv_montgomery_to_shenzhen_results.csv")
    res_df.to_csv(out_csv, index=False)

    print("\n" + "=" * 115, flush=True)
    print("TORCHXRAYVISION (CXR-PRETRAINED DENSENET-121) RESULTS: 100% MONTGOMERY (138) -> 100% SHENZHEN (662)", flush=True)
    print("=" * 115, flush=True)
    print(res_df.head(12).to_string(index=False), flush=True)
    print(f"\nSaved all {len(res_df)} rows to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
