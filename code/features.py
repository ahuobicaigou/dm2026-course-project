# -*- coding: utf-8 -*-
"""图像手工特征：颜色、纹理、边缘与局部块统计。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_bgr(path: Path, size: int | None = None) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    if size is not None:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def _lbp_hist(gray: np.ndarray, bins: int = 32) -> np.ndarray:
    g = gray.astype(np.int16)
    codes = np.zeros_like(g, dtype=np.uint8)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    center = g[1:-1, 1:-1]
    for i, (dy, dx) in enumerate(offsets):
        neigh = g[1 + dy : g.shape[0] - 1 + dy, 1 + dx : g.shape[1] - 1 + dx]
        codes[1:-1, 1:-1] |= ((neigh >= center).astype(np.uint8) << i)
    hist, _ = np.histogram(codes[1:-1, 1:-1], bins=bins, range=(0, 256), density=True)
    return hist.astype(np.float32)


def _hog_feature(gray: np.ndarray) -> np.ndarray:
    """OpenCV 5 移除了 HOGDescriptor，这里实现简化版 HOG。"""
    img = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.rad2deg(np.arctan2(gy, gx)) + 180.0) % 180.0
    cell = 8
    bins = 9
    n_cells = 64 // cell
    hist = np.zeros((n_cells, n_cells, bins), dtype=np.float32)
    bin_width = 180.0 / bins
    mag_c = mag.reshape(n_cells, cell, n_cells, cell).transpose(0, 2, 1, 3).reshape(n_cells, n_cells, -1)
    ang_c = ang.reshape(n_cells, cell, n_cells, cell).transpose(0, 2, 1, 3).reshape(n_cells, n_cells, -1)
    bin_id = np.clip((ang_c / bin_width).astype(int), 0, bins - 1)
    for b in range(bins):
        hist[:, :, b] = np.where(bin_id == b, mag_c, 0.0).sum(axis=2)
    feats = []
    for i in range(n_cells - 1):
        for j in range(n_cells - 1):
            block = hist[i : i + 2, j : j + 2].reshape(-1)
            block = block / (np.linalg.norm(block) + 1e-6)
            feats.append(block)
    return np.concatenate(feats, axis=0).astype(np.float32)


def global_image_feature(img_bgr: np.ndarray) -> np.ndarray:
    """颜色直方图 + 颜色矩 + LBP + HOG + 边缘统计 + 空间颜色。"""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    parts = []

    for ch, ranges in ((0, (0, 180)), (1, (0, 256)), (2, (0, 256))):
        hist = cv2.calcHist([hsv], [ch], None, [16], ranges).reshape(-1)
        hist = hist / (hist.sum() + 1e-8)
        parts.append(hist.astype(np.float32))

    hs = cv2.calcHist([hsv], [0, 1], None, [12, 12], [0, 180, 0, 256]).reshape(-1)
    hs = hs / (hs.sum() + 1e-8)
    parts.append(hs.astype(np.float32))

    moments = []
    for ch in cv2.split(hsv):
        moments.extend([float(ch.mean()), float(ch.std()), float(np.mean((ch - ch.mean()) ** 3))])
    parts.append(np.asarray(moments, dtype=np.float32))

    parts.append(_lbp_hist(gray, bins=32))
    parts.append(_hog_feature(gray))

    edges = cv2.Canny(gray, 80, 160)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    edge_stats = np.array(
        [
            edges.mean() / 255.0,
            float(lap.var()),
            float(gray.mean()),
            float(gray.std()),
        ],
        dtype=np.float32,
    )
    parts.append(edge_stats)

    h, w = gray.shape
    spatial = []
    for y0, y1 in ((0, h // 2), (h // 2, h)):
        for x0, x1 in ((0, w // 2), (w // 2, w)):
            patch = hsv[y0:y1, x0:x1]
            spatial.extend(patch.reshape(-1, 3).mean(axis=0).tolist())
            spatial.extend(patch.reshape(-1, 3).std(axis=0).tolist())
    parts.append(np.asarray(spatial, dtype=np.float32))
    return np.concatenate(parts, axis=0)


def patch_feature_map(img_bgr: np.ndarray, grid: int = 8) -> np.ndarray:
    """将图像划成 grid x grid 块，提取每块颜色/梯度统计，用于局部异常。"""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    h, w = gray.shape
    feats = []
    for i in range(grid):
        for j in range(grid):
            y0, y1 = i * h // grid, (i + 1) * h // grid
            x0, x1 = j * w // grid, (j + 1) * w // grid
            patch_hsv = hsv[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
            patch_g = gray[y0:y1, x0:x1].astype(np.float32)
            patch_m = mag[y0:y1, x0:x1]
            feat = np.concatenate(
                [
                    patch_hsv.mean(axis=0),
                    patch_hsv.std(axis=0),
                    np.array(
                        [
                            patch_g.mean(),
                            patch_g.std(),
                            patch_m.mean(),
                            patch_m.std(),
                            float((patch_m > 40).mean()),
                        ],
                        dtype=np.float32,
                    ),
                ]
            )
            feats.append(feat)
    return np.stack(feats, axis=0)


def extract_global_features(paths: list[Path], size: int = 160) -> np.ndarray:
    feats = [global_image_feature(read_bgr(p, size=size)) for p in paths]
    return np.stack(feats, axis=0)


def extract_patch_features(paths: list[Path], size: int = 160, grid: int = 8) -> np.ndarray:
    feats = [patch_feature_map(read_bgr(p, size=size), grid=grid) for p in paths]
    return np.stack(feats, axis=0)
