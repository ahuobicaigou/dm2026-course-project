# -*- coding: utf-8 -*-
"""任务2：图像异常检测。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, OneClassSVM
from scipy.stats import rankdata

from features import extract_global_features, extract_patch_features, read_bgr
from utils import DATA_ANOMALY, RESULTS, ensure_dir, save_fig, save_json, set_seed


def list_images(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.png"))


def patch_pca_scores(train_good_patches: np.ndarray, query_patches: np.ndarray, n_comp: int = 8) -> np.ndarray:
    """用正常样本局部块拟合 PCA，图像分数取重构误差的高分位均值。"""
    n, g, d = train_good_patches.shape
    scaler = StandardScaler()
    flat = scaler.fit_transform(train_good_patches.reshape(-1, d))
    pca = PCA(n_components=min(n_comp, d, flat.shape[0] - 1), random_state=42)
    pca.fit(flat)
    q = scaler.transform(query_patches.reshape(-1, d))
    recon = pca.inverse_transform(pca.transform(q))
    err = np.mean((q - recon) ** 2, axis=1).reshape(query_patches.shape[0], g)
    k = max(1, int(0.15 * g))
    topk = np.sort(err, axis=1)[:, -k:]
    return topk.mean(axis=1)


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thr = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-8, None)
    if len(thr) == 0:
        return float(np.median(scores))
    return float(thr[int(np.nanargmax(f1[:-1]))])


def eval_scores(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    auc = float(roc_auc_score(y_true, scores))
    ap = float(average_precision_score(y_true, scores))
    pred = (scores >= threshold).astype(int)
    return {
        "AUROC": auc,
        "AUPRC": ap,
        "F1": float(f1_score(y_true, pred, zero_division=0)),
        "Accuracy": float(accuracy_score(y_true, pred)),
        "threshold": float(threshold),
        "confusion": confusion_matrix(y_true, pred).tolist(),
    }


def template_residual_scores(train_good: list[Path], query: list[Path], size: int = 160) -> np.ndarray:
    """对齐工业图像上，用正常样本均值模板的标准化残差作为异常分数。"""
    import cv2

    stack = []
    for p in train_good:
        gray = cv2.cvtColor(read_bgr(p, size=size), cv2.COLOR_BGR2GRAY).astype(np.float32)
        stack.append(gray)
    arr = np.stack(stack, axis=0)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0) + 3.0
    scores = []
    for p in query:
        gray = cv2.cvtColor(read_bgr(p, size=size), cv2.COLOR_BGR2GRAY).astype(np.float32)
        resid = np.abs(gray - mean) / std
        k = max(1, int(0.08 * resid.size))
        scores.append(float(np.partition(resid.reshape(-1), -k)[-k:].mean()))
    return np.asarray(scores, dtype=float)


def run_category(cat: str, labels: dict, out: Path) -> dict:
    root = DATA_ANOMALY / cat
    train_good = list_images(root / "train" / "good")
    train_bad = list_images(root / "train" / "bad")
    test_paths = list_images(root / "test")
    y_test = np.array([0 if labels[f"{cat}/test/{p.name}"]["label"] == "good" else 1 for p in test_paths])

    print(f"[{cat}] extract features...")
    Xg = extract_global_features(train_good)
    Xb = extract_global_features(train_bad)
    Xt = extract_global_features(test_paths)
    Pg = extract_patch_features(train_good)
    Pt = extract_patch_features(test_paths)

    scaler = StandardScaler()
    Xg_s = scaler.fit_transform(Xg)
    Xb_s = scaler.transform(Xb)
    Xt_s = scaler.transform(Xt)

    results = {}

    # 1) 无监督：仅用正常样本
    Xtr = np.vstack([Xg_s, Xb_s])
    ytr = np.array([0] * len(Xg_s) + [1] * len(Xb_s))

    iso = IsolationForest(n_estimators=300, contamination="auto", random_state=42)
    iso.fit(Xg_s)
    iso_scores = -iso.score_samples(Xt_s)
    train_iso = np.concatenate([-iso.score_samples(Xg_s), -iso.score_samples(Xb_s)])
    results["IsolationForest"] = eval_scores(y_test, iso_scores, threshold=best_f1_threshold(ytr, train_iso))

    ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.08)
    ocsvm.fit(Xg_s)
    oc_scores = -ocsvm.decision_function(Xt_s)
    train_oc = np.concatenate([-ocsvm.decision_function(Xg_s), -ocsvm.decision_function(Xb_s)])
    results["OneClassSVM"] = eval_scores(y_test, oc_scores, threshold=best_f1_threshold(ytr, train_oc))

    pca_scores = patch_pca_scores(Pg, Pt)
    Pb = extract_patch_features(train_bad)
    train_pca = np.concatenate([patch_pca_scores(Pg, Pg), patch_pca_scores(Pg, Pb)])
    results["PatchPCA"] = eval_scores(y_test, pca_scores, threshold=best_f1_threshold(ytr, train_pca))

    tmpl_scores = template_residual_scores(train_good, test_paths)
    train_tmpl = np.concatenate(
        [template_residual_scores(train_good, train_good), template_residual_scores(train_good, train_bad)]
    )
    results["TemplateResidual"] = eval_scores(y_test, tmpl_scores, threshold=best_f1_threshold(ytr, train_tmpl))

    # 有监督模型用袋外/交叉验证分数选阈值，避免训练集过拟合概率
    rf = RandomForestClassifier(
        n_estimators=400, random_state=42, class_weight="balanced", oob_score=True, bootstrap=True
    )
    rf.fit(Xtr, ytr)
    rf_scores = rf.predict_proba(Xt_s)[:, 1]
    rf_oob = rf.oob_decision_function_[:, 1]
    results["RandomForest"] = eval_scores(y_test, rf_scores, threshold=best_f1_threshold(ytr, rf_oob))

    svm = SVC(kernel="rbf", C=4.0, gamma="scale", probability=True, class_weight="balanced", random_state=42)
    svm.fit(Xtr, ytr)
    svm_scores = svm.predict_proba(Xt_s)[:, 1]
    svm_cv = cross_val_predict(svm, Xtr, ytr, cv=5, method="predict_proba")[:, 1]
    results["SVM"] = eval_scores(y_test, svm_scores, threshold=best_f1_threshold(ytr, svm_cv))

    # 融合：hazelnut 用局部 PatchPCA，zipper 用全局 IsolationForest，再与 RF 概率秩平均
    local = pca_scores if cat == "hazelnut" else iso_scores
    local_tr = train_pca if cat == "hazelnut" else train_iso
    fusion = 0.5 * rankdata(local) / len(local) + 0.5 * rankdata(rf_scores) / len(rf_scores)
    fusion_tr = 0.5 * rankdata(local_tr) / len(local_tr) + 0.5 * rankdata(rf_oob) / len(rf_oob)
    results["Fusion"] = eval_scores(y_test, fusion, threshold=best_f1_threshold(ytr, fusion_tr))

    # 图：ROC / 分数分布
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    score_bank = {
        "IsolationForest": iso_scores,
        "OneClassSVM": oc_scores,
        "PatchPCA": pca_scores,
        "TemplateResidual": tmpl_scores,
        "RandomForest": rf_scores,
        "SVM": svm_scores,
        "Fusion": fusion,
    }
    for name, sc in score_bank.items():
        fpr, tpr, _ = roc_curve(y_test, sc)
        axes[0].plot(fpr, tpr, label=f"{name} ({results[name]['AUROC']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].set_title(f"{cat} ROC 曲线")
    axes[0].legend(fontsize=7)
    axes[1].hist(fusion[y_test == 0], bins=12, alpha=0.7, label="正常")
    axes[1].hist(fusion[y_test == 1], bins=12, alpha=0.7, label="异常")
    axes[1].set_title(f"{cat} 融合分数分布")
    axes[1].legend()
    save_fig(fig, out / f"{cat}_roc_score.png")

    # 样例
    fig, axes = plt.subplots(2, 4, figsize=(8.8, 4.6))
    good_idx = np.where(y_test == 0)[0][:4]
    bad_idx = np.where(y_test == 1)[0][:4]
    for i, idx in enumerate(good_idx):
        axes[0, i].imshow(read_bgr(test_paths[idx], 128)[:, :, ::-1])
        axes[0, i].set_title(f"正常 {fusion[idx]:.2f}", fontsize=8)
        axes[0, i].axis("off")
    for i, idx in enumerate(bad_idx):
        axes[1, i].imshow(read_bgr(test_paths[idx], 128)[:, :, ::-1])
        axes[1, i].set_title(f"异常 {fusion[idx]:.2f}", fontsize=8)
        axes[1, i].axis("off")
    save_fig(fig, out / f"{cat}_examples.png")

    return {
        "n_train_good": len(train_good),
        "n_train_bad": len(train_bad),
        "n_test": len(test_paths),
        "n_test_good": int((y_test == 0).sum()),
        "n_test_bad": int((y_test == 1).sum()),
        "methods": results,
    }


def main() -> None:
    set_seed(42)
    out = ensure_dir(RESULTS / "task2")
    labels = json.loads((DATA_ANOMALY / "image_anomaly_labels.json").read_text(encoding="utf-8"))
    summary = {}
    for cat in ("hazelnut", "zipper"):
        summary[cat] = run_category(cat, labels, out)
        print(cat, {k: v["AUROC"] for k, v in summary[cat]["methods"].items()})

    # 汇总柱状图
    methods = ["IsolationForest", "OneClassSVM", "PatchPCA", "TemplateResidual", "RandomForest", "SVM", "Fusion"]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    x = np.arange(len(methods))
    w = 0.35
    ax.bar(x - w / 2, [summary["hazelnut"]["methods"][m]["AUROC"] for m in methods], width=w, label="hazelnut")
    ax.bar(x + w / 2, [summary["zipper"]["methods"][m]["AUROC"] for m in methods], width=w, label="zipper")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("AUROC")
    ax.set_title("图像异常检测 AUROC 对比")
    ax.legend()
    save_fig(fig, out / "auroc_compare.png")
    save_json(summary, out / "metrics.json")


if __name__ == "__main__":
    main()
