# -*- coding: utf-8 -*-
"""任务3：气象时间序列预测 CO2。"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from utils import DATA_WEATHER, RESULTS, ensure_dir, save_fig, save_json, set_seed

WINDOW = 12
TARGET = "CO2 (ppm)"


def mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.clip(np.abs(y_true), 1e-6, None)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100)


def metrics(y_true, y_pred) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": mape(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
    }


def make_windows(values: np.ndarray, target: np.ndarray, window: int = WINDOW):
    xs, ys, idx = [], [], []
    for t in range(window, len(values)):
        xs.append(values[t - window : t].reshape(-1))
        ys.append(target[t])
        idx.append(t)
    return np.asarray(xs), np.asarray(ys), np.asarray(idx)


def main() -> None:
    set_seed(42)
    out = ensure_dir(RESULTS / "task3")
    df = pd.read_csv(DATA_WEATHER)
    df["date"] = pd.to_datetime(df["date"])
    feat_cols = [c for c in df.columns if c != "date"]
    raw = df[feat_cols].replace(-9999, np.nan)
    missing = {c: int(raw[c].isna().sum()) for c in feat_cols if raw[c].isna().any()}
    filled = raw.interpolate(method="linear", limit_direction="both")

    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    ax.plot(df["date"], filled[TARGET], lw=0.6, color="#1f4e79")
    ax.set_title("CO2 浓度时间序列（缺失值线性插值后）")
    ax.set_ylabel("CO2 (ppm)")
    save_fig(fig, out / "co2_series.png")

    corr = filled.corr(numeric_only=True)[TARGET].drop(TARGET).sort_values(key=np.abs, ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    corr.head(12).iloc[::-1].plot(kind="barh", ax=ax, color="#4c78a8")
    ax.set_title("与 CO2 相关性最高的气象指标")
    ax.set_xlabel("Pearson 相关系数")
    save_fig(fig, out / "corr_bar.png")

    values = filled[feat_cols].to_numpy(dtype=float)
    target = filled[TARGET].to_numpy(dtype=float)
    X, y, t_idx = make_windows(values, target, WINDOW)

    # 按时间顺序 80/20 划分，测试窗口可以使用此前历史
    split_time = int(len(df) * 0.8)
    train_mask = t_idx < split_time
    test_mask = t_idx >= split_time
    Xtr, Xte = X[train_mask], X[test_mask]
    ytr, yte = y[train_mask], y[test_mask]

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)

    # 持续性基线：用窗口最后一个时刻的 CO2
    last_co2_idx = feat_cols.index(TARGET)
    persist = Xte[:, (WINDOW - 1) * len(feat_cols) + last_co2_idx]

    models = {
        "Ridge": Ridge(alpha=1.0),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=180, learning_rate=0.08, max_depth=6, random_state=42
        ),
        "MLP": MLPRegressor(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=200,
            random_state=42,
            early_stopping=True,
            learning_rate_init=0.001,
        ),
    }

    preds = {"Persistence": persist}
    rows = [{"method": "Persistence", **metrics(yte, persist)}]
    print("Persistence", rows[-1], flush=True)
    y_scaler = StandardScaler()
    ytr_s = y_scaler.fit_transform(ytr.reshape(-1, 1)).ravel()
    for name, model in models.items():
        print("training", name, flush=True)
        if name == "MLP":
            model.fit(Xtr_s, ytr_s)
            pred = y_scaler.inverse_transform(model.predict(Xte_s).reshape(-1, 1)).ravel()
        else:
            model.fit(Xtr_s, ytr)
            pred = model.predict(Xte_s)
        preds[name] = pred
        rows.append({"method": name, **metrics(yte, pred)})
        print(name, rows[-1], flush=True)

    best = min(rows, key=lambda r: r["RMSE"])
    best_pred = preds[best["method"]]

    fig, ax = plt.subplots(figsize=(9.4, 3.8))
    show = min(800, len(yte))
    ax.plot(yte[:show], label="真实值", lw=1.1)
    ax.plot(best_pred[:show], label=f"{best['method']} 预测", lw=1.0)
    ax.set_title("测试集前段 CO2 预测对比")
    ax.set_xlabel("测试样本序号")
    ax.set_ylabel("CO2 (ppm)")
    ax.legend()
    save_fig(fig, out / "pred_curve.png")

    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.scatter(yte, best_pred, s=6, alpha=0.35)
    lims = [min(yte.min(), best_pred.min()), max(yte.max(), best_pred.max())]
    ax.plot(lims, lims, "r--", lw=1)
    ax.set_xlabel("真实 CO2")
    ax.set_ylabel("预测 CO2")
    ax.set_title(f"{best['method']} 预测散点图")
    save_fig(fig, out / "pred_scatter.png")

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    names = [r["method"] for r in rows]
    ax.bar(names, [r["RMSE"] for r in rows], color="#4c78a8")
    ax.set_ylabel("RMSE")
    ax.set_title("各模型测试集 RMSE")
    save_fig(fig, out / "rmse_compare.png")

    resid = yte - best_pred
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.hist(resid, bins=40, color="#72b7b2")
    ax.set_title("最佳模型残差分布")
    ax.set_xlabel("残差 (ppm)")
    save_fig(fig, out / "residual_hist.png")

    summary = {
        "n_rows": int(len(df)),
        "n_features": len(feat_cols),
        "window": WINDOW,
        "missing": missing,
        "split_time_index": split_time,
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "train_end": str(df["date"].iloc[split_time - 1]),
        "test_start": str(df["date"].iloc[split_time]),
        "metrics": rows,
        "best_method": best["method"],
        "best_metrics": best,
        "top_corr": {k: float(v) for k, v in corr.head(8).items()},
    }
    save_json(summary, out / "metrics.json")
    print("best", best)


if __name__ == "__main__":
    main()
