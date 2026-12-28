import os
import numpy as np
import pandas as pd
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
OUT_DIR = r"c:\Users\ICSN\OneDrive\Desktop\ml360\benchmark_output"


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

    lr_grid = GridSearchCV(
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        param_grid={"C": [0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]},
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

    X_tr_n, X_te_n = normalize(X_tr_s), normalize(X_te_s)
    svm_grid = GridSearchCV(
        SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
        param_grid={"C": [0.5, 1.0, 2.0, 5.0], "gamma": ["scale", 0.001, 0.01]},
        scoring="roc_auc",
        cv=cv,
    )
    svm_grid.fit(X_tr_n, y_tr)
    svm_probs = 1.0 / (1.0 + np.exp(-svm_grid.decision_function(X_te_n)))
    rows.append({
        "Features": feat_label,
        "Alignment": mode,
        "Model": f"Tuned SVM-RBF (C={svm_grid.best_params_['C']})",
        "Src_CV_AUC": round(svm_grid.best_score_, 4),
        **compute_metrics(y_te, svm_probs),
    })

    n_comp = min(64, X_tr_s.shape[0] - 1, X_tr_s.shape[1])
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

    ens_probs = 0.50 * lr_probs + 0.30 * svm_probs + 0.20 * mlp_probs
    rows.append({
        "Features": feat_label,
        "Alignment": mode,
        "Model": "Ensemble (LR+SVM+MLP)",
        "Src_CV_AUC": np.nan,
        **compute_metrics(y_te, ens_probs),
    })
    return rows


def main():
    base = np.load(os.path.join(OUT_DIR, "prep224_domain_inv_cache.npz"))
    mont_y, shen_y = base["mont_y"], base["shen_y"]

    txv = np.load(os.path.join(OUT_DIR, "txv_densenet121_all_cache.npz"))
    vit = np.load(os.path.join(OUT_DIR, "vit_b_16_feats_cache.npz"))
    swin = np.load(os.path.join(OUT_DIR, "swin_t_feats_cache.npz"))
    dn = np.load(os.path.join(OUT_DIR, "densenet121_feats_cache.npz"))
    rn = np.load(os.path.join(OUT_DIR, "resnet50_feats_cache.npz"))

    # L2-normalize each block before concatenation so no single backbone dominates by scale
    def fuse(*blocks):
        return np.hstack([normalize(b) for b in blocks])

    feature_sets = [
        ("TXV + ViT (1792d)", fuse(txv["mont_f"], vit["mont_f"]), fuse(txv["shen_f"], vit["shen_f"])),
        ("TXV + Swin (1792d)", fuse(txv["mont_f"], swin["mont_f"]), fuse(txv["shen_f"], swin["shen_f"])),
        ("TXV + ViT + Swin (2560d)", fuse(txv["mont_f"], vit["mont_f"], swin["mont_f"]), fuse(txv["shen_f"], vit["shen_f"], swin["shen_f"])),
        ("TXV + DenseNet + ResNet (4096d)", fuse(txv["mont_f"], dn["mont_f"], rn["mont_f"]), fuse(txv["shen_f"], dn["shen_f"], rn["shen_f"])),
        (
            "ALL Fused: TXV+ViT+Swin+DN+RN (5632d)",
            fuse(txv["mont_f"], vit["mont_f"], swin["mont_f"], dn["mont_f"], rn["mont_f"]),
            fuse(txv["shen_f"], vit["shen_f"], swin["shen_f"], dn["shen_f"], rn["shen_f"]),
        ),
    ]

    all_rows = []
    for feat_label, X_tr, X_te in feature_sets:
        for mode in ["source_only", "domain_align_zscore"]:
            all_rows.extend(run_suite(X_tr, mont_y, X_te, shen_y, feat_label, mode))

    res_df = pd.DataFrame(all_rows).sort_values(
        by=["Accuracy", "ROC_AUC"], ascending=[False, False]
    )
    out_csv = os.path.join(OUT_DIR, "txv_multibackbone_fusion_results.csv")
    res_df.to_csv(out_csv, index=False)

    print("\n" + "=" * 115, flush=True)
    print("MULTI-BACKBONE FUSION RESULTS: 100% MONTGOMERY (138) -> 100% SHENZHEN (662)", flush=True)
    print("=" * 115, flush=True)
    print(res_df.head(12).to_string(index=False), flush=True)
    print(f"\nSaved all {len(res_df)} rows to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
