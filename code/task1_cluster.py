# -*- coding: utf-8 -*-
"""任务1：工业图像无监督聚类。"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from features import extract_global_features, read_bgr
from utils import DATA_CLUSTER, RESULTS, ensure_dir, save_fig, save_json, set_seed


def cluster_purity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    total = 0
    for c in np.unique(y_pred):
        mask = y_pred == c
        if mask.sum() == 0:
            continue
        total += Counter(y_true[mask]).most_common(1)[0][1]
    return total / len(y_true)


def hungarian_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, np.ndarray]:
    labels = sorted(set(y_true.tolist()))
    clusters = sorted(set(y_pred.tolist()))
    cost = np.zeros((len(clusters), len(labels)), dtype=int)
    for i, c in enumerate(clusters):
        for j, lab in enumerate(labels):
            cost[i, j] = np.sum((y_pred == c) & (y_true == lab))
    # 穷举 6! 可接受；这里用贪心匹配作为稳定实现
    mapping = {}
    used = set()
    pairs = [(cost[i, j], i, j) for i in range(len(clusters)) for j in range(len(labels))]
    pairs.sort(reverse=True)
    assigned_c, assigned_l = set(), set()
    for _, i, j in pairs:
        if i in assigned_c or j in assigned_l:
            continue
        mapping[clusters[i]] = labels[j]
        assigned_c.add(i)
        assigned_l.add(j)
    mapped = np.array([mapping.get(c, labels[0]) for c in y_pred])
    acc = float((mapped == y_true).mean())
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    lab2i = {lab: i for i, lab in enumerate(labels)}
    for t, p in zip(y_true, mapped):
        cm[lab2i[t], lab2i[p]] += 1
    return acc, cm


def main() -> None:
    set_seed(42)
    out = ensure_dir(RESULTS / "task1")
    img_dir = DATA_CLUSTER / "dataset"
    label_map = json.loads((DATA_CLUSTER / "cluster_labels.json").read_text(encoding="utf-8"))
    paths = sorted(img_dir.glob("*.png"))
    names = [p.name for p in paths]
    y_str = np.array([label_map[n] for n in names])
    classes = sorted(set(y_str.tolist()))
    class2id = {c: i for i, c in enumerate(classes)}
    y = np.array([class2id[c] for c in y_str])

    cache = out / "features.npy"
    if cache.exists():
        X = np.load(cache)
    else:
        print("extracting cluster features...")
        X = extract_global_features(paths, size=160)
        np.save(cache, X)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X).astype(np.float64)
    pca = PCA(n_components=50, random_state=42)
    Xp = pca.fit_transform(Xs).astype(np.float64)
    print(f"feature dim {X.shape[1]} -> pca {Xp.shape[1]}")

    methods = {
        "KMeans": KMeans(n_clusters=6, n_init=30, random_state=42),
        "GMM": GaussianMixture(
            n_components=6, covariance_type="diag", reg_covar=1e-4, random_state=42, n_init=5
        ),
        "Agglomerative": AgglomerativeClustering(n_clusters=6, linkage="ward"),
        "Spectral": SpectralClustering(
            n_clusters=6, affinity="rbf", gamma=0.05, random_state=42, assign_labels="kmeans"
        ),
    }

    rows = []
    preds = {}
    for name, model in methods.items():
        if name == "GMM":
            pred = model.fit_predict(Xp)
        else:
            pred = model.fit_predict(Xp)
        preds[name] = pred
        acc, _ = hungarian_accuracy(y_str, pred)
        row = {
            "method": name,
            "ARI": float(adjusted_rand_score(y, pred)),
            "NMI": float(normalized_mutual_info_score(y, pred)),
            "Homogeneity": float(homogeneity_score(y, pred)),
            "Completeness": float(completeness_score(y, pred)),
            "V-measure": float(v_measure_score(y, pred)),
            "Purity": float(cluster_purity(y, pred)),
            "MappedAcc": float(acc),
            "Silhouette": float(silhouette_score(Xp, pred)),
        }
        rows.append(row)
        print(name, row)

    best = max(rows, key=lambda r: (r["ARI"], r["NMI"]))
    best_pred = preds[best["method"]]
    acc, cm = hungarian_accuracy(y_str, best_pred)

    # 对比图
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    metrics = ["ARI", "NMI", "Purity", "MappedAcc", "Silhouette"]
    x = np.arange(len(rows))
    width = 0.15
    for i, m in enumerate(metrics):
        ax.bar(x + (i - 2) * width, [r[m] for r in rows], width=width, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels([r["method"] for r in rows])
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("分数")
    ax.set_title("不同聚类算法对比")
    ax.legend(ncol=5, fontsize=8, loc="upper center")
    save_fig(fig, out / "method_compare.png")

    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("匹配后的聚类标签")
    ax.set_ylabel("真实类别")
    ax.set_title(f"{best['method']} 混淆矩阵（匈牙利匹配）")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    save_fig(fig, out / "confusion_matrix.png")

    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto")
    Z = tsne.fit_transform(Xp)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))
    for i, c in enumerate(classes):
        mask = y == i
        axes[0].scatter(Z[mask, 0], Z[mask, 1], s=12, label=c, alpha=0.85)
    axes[0].set_title("t-SNE（真实类别，仅用于可视化）")
    axes[0].legend(fontsize=7, markerscale=1.2)
    for c in np.unique(best_pred):
        mask = best_pred == c
        axes[1].scatter(Z[mask, 0], Z[mask, 1], s=12, label=f"簇{c}", alpha=0.85)
    axes[1].set_title(f"t-SNE（{best['method']} 聚类结果）")
    axes[1].legend(fontsize=7, markerscale=1.2)
    save_fig(fig, out / "tsne.png")

    # 每类样例
    fig, axes = plt.subplots(2, 6, figsize=(10.5, 3.8))
    for i, c in enumerate(classes):
        idxs = np.where(y_str == c)[0][:2]
        for r, idx in enumerate(idxs):
            img = read_bgr(paths[idx], size=128)
            axes[r, i].imshow(img[:, :, ::-1])
            axes[r, i].set_title(c if r == 0 else "", fontsize=9)
            axes[r, i].axis("off")
    save_fig(fig, out / "class_examples.png")

    # 肘部法则 / 轮廓系数选 k
    ks = list(range(2, 11))
    inertias, sils = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(Xp)
        inertias.append(float(km.inertia_))
        sils.append(float(silhouette_score(Xp, km.labels_)))
    fig, ax1 = plt.subplots(figsize=(6.4, 4.0))
    ax1.plot(ks, inertias, marker="o", color="#1f77b4")
    ax1.set_xlabel("聚类数 k")
    ax1.set_ylabel("簇内平方和", color="#1f77b4")
    ax2 = ax1.twinx()
    ax2.plot(ks, sils, marker="s", color="#d62728")
    ax2.set_ylabel("轮廓系数", color="#d62728")
    ax1.set_title("KMeans 的 k 选择")
    save_fig(fig, out / "k_selection.png")

    summary = {
        "n_images": len(paths),
        "n_classes": 6,
        "feature_dim": int(X.shape[1]),
        "pca_dim": int(Xp.shape[1]),
        "pca_variance": float(pca.explained_variance_ratio_.sum()),
        "methods": rows,
        "best_method": best["method"],
        "best_metrics": best,
        "k_selection": {"k": ks, "inertia": inertias, "silhouette": sils},
        "classes": classes,
    }
    save_json(summary, out / "metrics.json")
    print("best", best)


if __name__ == "__main__":
    main()
