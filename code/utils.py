# -*- coding: utf-8 -*-
"""通用路径、绘图与结果保存工具。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_CLUSTER = ROOT / "Cluster" / "Cluster"
DATA_ANOMALY = ROOT / "Image_Anomaly_Detection" / "Image_Anomaly_Detection"
DATA_WEATHER = ROOT / "weather.csv"
DATA_THYROID = ROOT / "thyroid" / "thyroid"
RESULTS = ROOT / "results"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.dpi"] = 160
plt.rcParams["axes.grid"] = False


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_fig(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
