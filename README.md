# 数据挖掘导论2026课程大作业

代码仓库：https://github.com/ahuobicaigou/dm2026-course-project

本仓库完成四项必做任务，并选做拓展作业一（跨模态异常检测）。

- 任务1：工业图像无监督聚类
- 任务2：hazelnut / zipper 图像异常检测
- 任务3：用过去2小时气象指标预测下一时刻 CO2
- 任务4：甲状腺无监督疾病判断
- 拓展一：图像与表格异常检测的统一框架分析

## 环境配置

建议使用 Python 3.11。在项目根目录执行：

```bash
pip install -r requirements.txt
```

主要依赖：`numpy`、`pandas`、`scikit-learn`、`matplotlib`、`opencv-python`、`scipy`、`python-docx`、`pywin32`。

当前代码不依赖 GPU。若只需复现实验、不重新生成 Word/PDF 报告，可以不安装 `python-docx` 和 `pywin32`。

## 数据位置

请保持下列相对路径不变：

- `Cluster/Cluster/dataset/` 与 `Cluster/Cluster/cluster_labels.json`
- `Image_Anomaly_Detection/Image_Anomaly_Detection/`
- `weather.csv`
- `thyroid/thyroid/train-set.csv` 与 `test-set.csv`

## 运行方法

在项目根目录执行：

```bash
cd code
python run_all.py
```

也可以单独运行：

```bash
python task1_cluster.py
python task2_anomaly.py
python task3_forecast.py
python task4_thyroid.py
python task5_crossmodal.py
```

全部结果会写入 `results/`，包括指标 JSON 和图表。

若已安装 Microsoft Word，可继续生成报告：

```bash
python generate_report.py
```

报告和分工说明会输出到 `report/`。

## 方法摘要

1. 聚类：颜色/纹理/HOG 特征 + 标准化 + PCA + KMeans，标签只用于评估。
2. 图像异常检测：全局特征与局部块特征结合，比较无监督单类模型和有监督分类器，并做秩融合。
3. 时间序列：缺失值线性插值，按时间 80/20 划分，窗口长度为 12，主模型为 Ridge。
4. 疾病判断：仅用正常样本训练 Isolation Forest 等单类模型，阈值取训练集分数 95% 分位。
5. 拓展：用同一套“正常模式建模 + 偏离打分”流程分别处理表格特征和图像特征。

## 目录说明

```text
code/                 实验与报告生成代码
results/              指标与图表
report/               课程报告与分工说明
requirements.txt      依赖列表
```

## 提交说明

本小组仅有程子涵一人，全部任务由其独立完成。课程要求提交报告 PDF、代码仓库链接和分工明细。代码仓库链接：https://github.com/ahuobicaigou/dm2026-course-project
