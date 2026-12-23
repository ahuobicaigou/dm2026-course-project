# -*- coding: utf-8 -*-
"""拓展一：跨模态异常检测统一框架实验。"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from features import extract_global_features, extract_patch_features
from task2_anomaly import list_images, patch_pca_scores
from utils import DATA_ANOMALY, DATA_THYROID, RESULTS, ensure_dir, save_fig, save_json, set_seed


def unified_scores(X_normal: np.ndarray, X_query: np.ndarray) -> dict[str, np.ndarray]:
    scaler = StandardScaler()
    Zn = scaler.fit_transform(X_normal)
    Zq = scaler.transform(X_query)
    iso = IsolationForest(n_estimators=300, random_state=42)
    iso.fit(Zn)
    oc = OneClassSVM(kernel="rbf", gamma="scale", nu=0.08)
    oc.fit(Zn)
    pca = PCA(n_components=min(8, Zn.shape[1], Zn.shape[0] - 1), random_state=42)
    pca.fit(Zn)
    recon = pca.inverse_transform(pca.transform(Zq))
    return {
        "IsolationForest": -iso.score_samples(Zq),
        "OneClassSVM": -oc.decision_function(Zq),
        "PCA-Recon": np.mean((Zq - recon) ** 2, axis=1),
    }


def eval_auc(y, scores) -> dict:
    return {
        "AUROC": float(roc_auc_score(y, scores)),
        "AUPRC": float(average_precision_score(y, scores)),
    }


def main() -> None:
    set_seed(42)
    out = ensure_dir(RESULTS / "extension")

    # 表格模态：甲状腺
    train = pd.read_csv(DATA_THYROID / "train-set.csv")
    test = pd.read_csv(DATA_THYROID / "test-set.csv")
    feat_cols = list(train.columns)
    Xn = train[feat_cols].to_numpy(float)
    Xq = test[feat_cols].to_numpy(float)
    y_tab = test["label"].to_numpy(int)
    tab_scores = unified_scores(Xn, Xq)
    tab_metrics = {k: eval_auc(y_tab, v) for k, v in tab_scores.items()}

    # 图像模态：两类分别做，再汇总
    labels = json.loads((DATA_ANOMALY / "image_anomaly_labels.json").read_text(encoding="utf-8"))
    img_metrics = {}
    for cat in ("hazelnut", "zipper"):
        root = DATA_ANOMALY / cat
        good = list_images(root / "train" / "good")
        test_paths = list_images(root / "test")
        y = np.array([0 if labels[f"{cat}/test/{p.name}"]["label"] == "good" else 1 for p in test_paths])
        Xg = extract_global_features(good)
        Xt = extract_global_features(test_paths)
        scores = unified_scores(Xg, Xt)
        Pg = extract_patch_features(good)
        Pt = extract_patch_features(test_paths)
        scores["PatchPCA"] = patch_pca_scores(Pg, Pt)
        img_metrics[cat] = {k: eval_auc(y, v) for k, v in scores.items()}

    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    methods = ["IsolationForest", "OneClassSVM", "PCA-Recon"]
    x = np.arange(len(methods))
    axes[0].bar(x, [tab_metrics[m]["AUROC"] for m in methods], color="#4c78a8")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(methods, rotation=15, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("表格模态（甲状腺）AUROC")
    img_methods = ["IsolationForest", "OneClassSVM", "PCA-Recon", "PatchPCA"]
    w = 0.35
    x2 = np.arange(len(img_methods))
    axes[1].bar(x2 - w / 2, [img_metrics["hazelnut"][m]["AUROC"] for m in img_methods], width=w, label="hazelnut")
    axes[1].bar(x2 + w / 2, [img_metrics["zipper"][m]["AUROC"] for m in img_methods], width=w, label="zipper")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(img_methods, rotation=15, ha="right")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("图像模态 AUROC")
    axes[1].legend()
    save_fig(fig, out / "crossmodal_auroc.png")

    summary = {
        "framework": [
            "模态相关特征提取",
            "仅用正常样本估计正常模式",
            "计算偏离分数",
            "用正常分数分位数给出判定阈值",
        ],
        "tabular": tab_metrics,
        "image": img_metrics,
    }
    save_json(summary, out / "metrics.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
