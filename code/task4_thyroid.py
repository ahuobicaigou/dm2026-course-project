# -*- coding: utf-8 -*-
"""任务4：甲状腺无监督疾病判断。"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.covariance import EllipticEnvelope
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from utils import DATA_THYROID, RESULTS, ensure_dir, save_fig, save_json, set_seed


def eval_at_threshold(y_true, scores, threshold) -> dict:
    pred = (scores >= threshold).astype(int)
    return {
        "AUROC": float(roc_auc_score(y_true, scores)),
        "AUPRC": float(average_precision_score(y_true, scores)),
        "F1": float(f1_score(y_true, pred, zero_division=0)),
        "Precision": float(precision_score(y_true, pred, zero_division=0)),
        "Recall": float(recall_score(y_true, pred, zero_division=0)),
        "Accuracy": float(accuracy_score(y_true, pred)),
        "threshold": float(threshold),
        "confusion": confusion_matrix(y_true, pred).tolist(),
    }


def pca_recon_scores(Xtr, Xq, n_comp=3) -> tuple[np.ndarray, np.ndarray]:
    pca = PCA(n_components=n_comp, random_state=42)
    pca.fit(Xtr)
    def score(X):
        recon = pca.inverse_transform(pca.transform(X))
        return np.mean((X - recon) ** 2, axis=1)
    return score(Xtr), score(Xq)


def mahalanobis_scores(Xtr, Xq) -> tuple[np.ndarray, np.ndarray]:
    mu = Xtr.mean(axis=0)
    cov = np.cov(Xtr, rowvar=False) + 1e-6 * np.eye(Xtr.shape[1])
    inv = np.linalg.inv(cov)
    def score(X):
        d = X - mu
        return np.einsum("ij,jk,ik->i", d, inv, d)
    return score(Xtr), score(Xq)


def main() -> None:
    set_seed(42)
    out = ensure_dir(RESULTS / "task4")
    train = pd.read_csv(DATA_THYROID / "train-set.csv")
    test = pd.read_csv(DATA_THYROID / "test-set.csv")
    feat_cols = [c for c in train.columns]
    Xtr_raw = train[feat_cols].to_numpy(dtype=float)
    Xte_raw = test[feat_cols].to_numpy(dtype=float)
    y = test["label"].to_numpy(dtype=int)

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr_raw)
    Xte = scaler.transform(Xte_raw)

    # EDA
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.6))
    for i, c in enumerate(feat_cols):
        ax = axes[i // 3, i % 3]
        ax.hist(Xtr[:, i], bins=30, alpha=0.65, density=True, label="训练正常")
        ax.hist(Xte[y == 0, i], bins=30, alpha=0.45, density=True, label="测试正常")
        ax.hist(Xte[y == 1, i], bins=20, alpha=0.55, density=True, label="测试患病")
        ax.set_title(c)
    axes[0, 0].legend(fontsize=7)
    save_fig(fig, out / "feature_hist.png")

    pca2 = PCA(n_components=2, random_state=42).fit(Xtr)
    Ztr = pca2.transform(Xtr)
    Zte = pca2.transform(Xte)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.scatter(Ztr[:, 0], Ztr[:, 1], s=8, alpha=0.35, label="训练正常")
    ax.scatter(Zte[y == 0, 0], Zte[y == 0, 1], s=8, alpha=0.35, label="测试正常")
    ax.scatter(Zte[y == 1, 0], Zte[y == 1, 1], s=16, alpha=0.9, label="测试患病", marker="x")
    ax.set_title("甲状腺特征 PCA 二维投影")
    ax.legend(fontsize=8)
    save_fig(fig, out / "pca_scatter.png")

    methods = {}

    iso = IsolationForest(n_estimators=400, contamination="auto", random_state=42)
    iso.fit(Xtr)
    methods["IsolationForest"] = (-iso.score_samples(Xtr), -iso.score_samples(Xte))

    oc = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)
    oc.fit(Xtr)
    methods["OneClassSVM"] = (-oc.decision_function(Xtr), -oc.decision_function(Xte))

    lof = LocalOutlierFactor(n_neighbors=35, novelty=True, contamination="auto")
    lof.fit(Xtr)
    methods["LOF"] = (-lof.score_samples(Xtr), -lof.score_samples(Xte))

    ee = EllipticEnvelope(contamination=0.05, random_state=42)
    ee.fit(Xtr)
    methods["EllipticEnvelope"] = (-ee.score_samples(Xtr), -ee.score_samples(Xte))

    methods["PCA-Recon"] = pca_recon_scores(Xtr, Xte, n_comp=3)
    methods["Mahalanobis"] = mahalanobis_scores(Xtr, Xte)

    rows = []
    score_test = {}
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    for name, (tr_s, te_s) in methods.items():
        # 无监督阈值：训练集正常分数的 95% 分位
        thr = float(np.quantile(tr_s, 0.95))
        row = {"method": name, **eval_at_threshold(y, te_s, thr)}
        rows.append(row)
        score_test[name] = te_s
        fpr, tpr, _ = roc_curve(y, te_s)
        ax.plot(fpr, tpr, label=f"{name} ({row['AUROC']:.3f})")
        print(name, row)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title("甲状腺异常检测 ROC")
    ax.legend(fontsize=7)
    save_fig(fig, out / "roc.png")

    best = max(rows, key=lambda r: (r["AUROC"], r["AUPRC"]))
    best_scores = score_test[best["method"]]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.hist(best_scores[y == 0], bins=30, alpha=0.7, label="不患病")
    ax.hist(best_scores[y == 1], bins=20, alpha=0.7, label="患病")
    ax.axvline(best["threshold"], color="k", ls="--", label="训练95%阈值")
    ax.set_title(f"{best['method']} 异常分数分布")
    ax.legend()
    save_fig(fig, out / "score_hist.png")

    cm = np.array(best["confusion"])
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["预测正常", "预测患病"])
    ax.set_yticklabels(["真实正常", "真实患病"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    ax.set_title(f"{best['method']} 混淆矩阵")
    fig.colorbar(im, ax=ax, fraction=0.046)
    save_fig(fig, out / "confusion.png")

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    names = [r["method"] for r in rows]
    x = np.arange(len(names))
    ax.bar(x - 0.18, [r["AUROC"] for r in rows], width=0.36, label="AUROC")
    ax.bar(x + 0.18, [r["AUPRC"] for r in rows], width=0.36, label="AUPRC")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("无监督方法对比")
    ax.legend()
    save_fig(fig, out / "method_compare.png")

    summary = {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "n_test_pos": int(y.sum()),
        "n_test_neg": int((y == 0).sum()),
        "feature_dim": len(feat_cols),
        "methods": rows,
        "best_method": best["method"],
        "best_metrics": best,
        "train_describe": train.describe().to_dict(),
    }
    save_json(summary, out / "metrics.json")
    print("best", best)


if __name__ == "__main__":
    main()
