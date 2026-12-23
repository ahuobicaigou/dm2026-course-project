# -*- coding: utf-8 -*-
"""依次运行四个必做任务与拓展实验。"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TASKS = [
    "task1_cluster.py",
    "task2_anomaly.py",
    "task3_forecast.py",
    "task4_thyroid.py",
    "task5_crossmodal.py",
]


def main() -> None:
    for name in TASKS:
        print("=" * 60)
        print("running", name)
        runpy.run_path(str(HERE / name), run_name="__main__")


if __name__ == "__main__":
    main()
