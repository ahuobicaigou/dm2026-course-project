# -*- coding: utf-8 -*-
"""根据实验结果生成课程报告 Word/PDF 与分工说明。"""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPORT = ROOT / "report"


def set_run_font(run, name_cn="宋体", name_en="Times New Roman", size=12, bold=False):
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = name_en
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name_cn)


def add_heading_cn(doc, text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    size = 16 if level == 1 else 14 if level == 2 else 12
    set_run_font(run, "黑体", "Times New Roman", size, bold=True)
    return p


def add_para(doc, text, first_line=True, size=12, bold=False, align="justify"):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_after = Pt(4)
    if first_line:
        pf.first_line_indent = Cm(0.74)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = p.add_run(text)
    set_run_font(run, "宋体", "Times New Roman", size, bold=bold)
    return p


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run(text)
    set_run_font(run, "宋体", "Times New Roman", 10.5)
    return p


def add_figure(doc, path: Path, caption: str, width=14.5):
    if path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path), width=Cm(width))
        add_caption(doc, caption)


def add_table(doc, headers, rows, caption):
    add_caption(doc, caption)
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(str(h))
        set_run_font(run, "黑体", "Times New Roman", 10.5, bold=True)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r, row in enumerate(rows, start=1):
        for c, val in enumerate(row):
            cell = table.rows[r].cells[c]
            cell.text = ""
            run = cell.paragraphs[0].add_run(str(val))
            set_run_font(run, "宋体", "Times New Roman", 10.5)
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph()


def fmt(x, n=3):
    return f"{float(x):.{n}f}"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def build_report() -> Path:
    t1 = load_json(RESULTS / "task1" / "metrics.json")
    t2 = load_json(RESULTS / "task2" / "metrics.json")
    t3 = load_json(RESULTS / "task3" / "metrics.json")
    t4 = load_json(RESULTS / "task4" / "metrics.json")
    ext = load_json(RESULTS / "extension" / "metrics.json")

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.8)
    section.right_margin = Cm(2.8)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("数据挖掘导论课程报告")
    set_run_font(run, "黑体", "Times New Roman", 18, bold=True)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = sub.add_run("图像聚类、异常检测、时间序列预测与无监督疾病判断")
    set_run_font(run, "宋体", "Times New Roman", 14)

    info = doc.add_paragraph()
    info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = info.add_run("程子涵    24371407    计算机学院")
    set_run_font(run, "宋体", "Times New Roman", 12)

    add_heading_cn(doc, "摘要", 1)
    add_para(
        doc,
        "本报告完成数据挖掘导论2026课程大作业的四项必做任务，并选做拓展作业一“跨模态异常检测”。"
        "任务一将工业图像表示为颜色、纹理与边缘联合特征，经标准化和主成分分析后进行无监督聚类，"
        f"KMeans 在外部指标上取得 ARI={fmt(t1['best_metrics']['ARI'])}、NMI={fmt(t1['best_metrics']['NMI'])}。"
        "任务二针对 hazelnut 与 zipper 两类图像，分别构建仅依赖正常样本的无监督检测器和利用训练集标签的监督检测器，"
        f"融合模型在两类测试集上的 AUROC 分别为 {fmt(t2['hazelnut']['methods']['Fusion']['AUROC'])} 与 "
        f"{fmt(t2['zipper']['methods']['Fusion']['AUROC'])}。"
        "任务三对气象序列做缺失值插值、标准化和长度为12的滑动窗口切分，用过去2小时全部指标预测下一时刻二氧化碳浓度，"
        f"Ridge 回归在测试集上取得 RMSE={fmt(t3['best_metrics']['RMSE'])} ppm、R²={fmt(t3['best_metrics']['R2'])}。"
        "任务四在仅含正常样本的甲状腺训练集上学习正常模式，"
        f"Isolation Forest 在测试集上取得 AUROC={fmt(t4['best_metrics']['AUROC'])}。"
        "拓展部分给出统一的“特征提取—正常模式建模—偏离打分”框架，并分析图像与表格两种模态在特征设计和局部异常上的差异。",
    )
    add_para(doc, "关键词：聚类；异常检测；时间序列预测；无监督学习；跨模态分析", first_line=False, bold=True)

    add_heading_cn(doc, "1 引言", 1)
    add_heading_cn(doc, "1.1 任务背景与目标", 2)
    add_para(
        doc,
        "数据挖掘的核心任务之一，是从高维、异构观测中发现结构、识别偏离并预测未来状态。"
        "本次大作业覆盖四类典型问题：无监督图像聚类、图像异常检测、多变量时间序列预测，以及仅利用正常样本的疾病判断。"
        "四项任务分别对应课程中的聚类、异常检测、回归与无监督建模内容。报告按“问题形式化—数据处理—方法设计—实验评估”组织，"
        "所有可复现实验代码与图表均随作业一并提交。",
    )
    add_heading_cn(doc, "1.2 数据集与实验环境", 2)
    add_para(
        doc,
        "任务一使用 Cluster 数据集，共600张图像、6个类别，每类100张，图像分辨率为1024×1024。"
        "任务二使用 Image_Anomaly_Detection 数据集，包含 hazelnut 与 zipper 两类；每类训练集有正常样本200张、异常样本50张，测试集同时包含正常与异常图像。"
        "任务三使用 weather.csv，记录德国某气象站2020年1月1日至7月1日、每隔10分钟采集的21个气象指标，共26200条。"
        "任务四使用脱敏后的甲状腺数据，训练集1839条均为正常样本，测试集1933条，其中患病94条、不患病1839条，特征维度为6。"
        "实验在 Windows 环境下使用 Python 3.11、NumPy、Pandas、scikit-learn、OpenCV 与 Matplotlib 完成。",
    )
    add_heading_cn(doc, "1.3 报告组织结构", 2)
    add_para(
        doc,
        "第2至第5章依次报告四项必做任务，第6章讨论跨模态异常检测，第7章总结主要结论与局限。",
    )

    # Task 1
    add_heading_cn(doc, "2 任务一：图像无监督聚类", 1)
    add_heading_cn(doc, "2.1 问题的形式化描述", 2)
    add_para(
        doc,
        "给定无标签图像集合 X={x1,x2,...,xN}，N=600。目标是学习映射 f，将每张图像分配到 K=6 个簇之一，"
        "使得同一簇内图像在视觉语义上尽可能一致、不同簇之间尽可能分离。训练阶段不使用类别标签；"
        "cluster_labels.json 仅用于事后评估。聚类结果本身没有固定类别名，因此外部指标采用对标签置换不敏感的 ARI、NMI、纯度和匈牙利匹配准确率。",
    )
    add_heading_cn(doc, "2.2 图像特征处理", 2)
    add_para(
        doc,
        "原始图像维度很高，且同类图像仍存在姿态与局部纹理变化，因此先将图像缩放到160×160，再提取联合手工特征："
        "HSV 三通道16维直方图、H-S 二维直方图、颜色矩、32维 LBP 直方图、简化 HOG、Canny 边缘密度与拉普拉斯方差，以及2×2空间分块的颜色均值和标准差。"
        "最终每张图像得到2025维特征。随后用 StandardScaler 做零均值单位方差标准化，再用 PCA 保留50维，累计解释方差约为"
        f"{fmt(t1['pca_variance']*100,1)}%。标准化避免颜色直方图与梯度特征量纲差异主导距离，PCA 则抑制冗余并降低后续聚类的数值不稳定性。",
    )
    add_figure(doc, RESULTS / "task1" / "class_examples.png", "图2-1 六个类别的代表性图像")
    add_heading_cn(doc, "2.3 聚类算法选择", 2)
    add_para(
        doc,
        "本任务比较四类经典聚类方法。KMeans 以簇内平方和最小为目标，适合近似球形、规模接近的簇，与本数据每类100张的设定相符。"
        "高斯混合模型用对角协方差刻画各簇分布，可看作软聚类。层次聚类采用 Ward 连接，逐步合并方差增量最小的簇。"
        "谱聚类先根据 RBF 相似度构造图，再在拉普拉斯特征空间中划分。主方法选择 KMeans，原因是特征空间中六类已经形成较紧致的团块，"
        "且 KMeans 实现稳定、可解释性强。内部选 k 时同时观察簇内平方和与轮廓系数。",
    )
    add_figure(doc, RESULTS / "task1" / "k_selection.png", "图2-2 KMeans 的肘部曲线与轮廓系数")
    add_para(
        doc,
        "图2-2显示，轮廓系数在 k=5 时最高，k=6 时仍保持较高水平。由于题目已知存在6个语义类别，且外部评估以6类标签为参照，"
        "最终仍取 k=6。这说明内部指标更关注几何紧致性，而课程任务更关注与真实类别结构的一致性，二者并不总是给出相同的最优 k。",
    )
    add_heading_cn(doc, "2.4 聚类效果评估", 2)
    rows = []
    for m in t1["methods"]:
        rows.append(
            [
                m["method"],
                fmt(m["ARI"]),
                fmt(m["NMI"]),
                fmt(m["Purity"]),
                fmt(m["MappedAcc"]),
                fmt(m["Silhouette"]),
            ]
        )
    add_table(
        doc,
        ["方法", "ARI", "NMI", "纯度", "匹配准确率", "轮廓系数"],
        rows,
        "表2-1 不同聚类算法的评估结果",
    )
    add_figure(doc, RESULTS / "task1" / "method_compare.png", "图2-3 不同聚类算法指标对比")
    add_figure(doc, RESULTS / "task1" / "tsne.png", "图2-4 t-SNE 可视化：真实类别与 KMeans 结果")
    add_figure(doc, RESULTS / "task1" / "confusion_matrix.png", "图2-5 KMeans 经标签匹配后的混淆矩阵")
    add_para(
        doc,
        "KMeans、GMM 与 Ward 层次聚类均得到完全一致的划分，ARI、NMI、纯度和匹配准确率都达到1.000，说明在当前特征表示下六类图像线性可分性很强。"
        "t-SNE 图中六类形成彼此分离的团块，与定量结果一致。谱聚类表现明显较差，ARI 仅为0.350，原因是 RBF 图对带宽敏感，"
        "部分样本的近邻关系跨越了真实类别边界。轮廓系数约为0.525，低于外部指标，说明簇内仍存在姿态和纹理差异，但这些差异没有破坏类别可分性。"
        "本任务的主要局限是使用了针对工业图像设计的手工特征；若类别外观更接近，仅靠颜色和纹理可能不够，需要更强的深度表征。",
    )

    # Task 2
    add_heading_cn(doc, "3 任务二：图像异常检测", 1)
    add_heading_cn(doc, "3.1 问题的形式化描述", 2)
    add_para(
        doc,
        "对类别 c∈{hazelnut, zipper}，训练集包含正常图像集合 G_c 与异常图像集合 B_c，测试集为待判定图像。"
        "目标是学习异常分数函数 s_c(x)，使异常图像得分高于正常图像，并进一步给出正常/异常判定。"
        "评估以阈值无关的 AUROC、AUPRC 为主，同时报告在训练集上选定阈值后的 F1 与准确率。两类物体外观差异大，因此分别建模，不共享参数。",
    )
    add_heading_cn(doc, "3.2 图像特征处理", 2)
    add_para(
        doc,
        "异常检测同时使用两类特征。全局特征与任务一相同，用于刻画整体颜色、纹理和形状变化。"
        "局部特征将图像划分为8×8网格，对每个块提取 HSV 均值与标准差、灰度均值与标准差、梯度幅值统计和高梯度像素比例，用于发现划痕、破洞等局部缺陷。"
        "所有特征仅在对应类别的训练数据上拟合标准化器，避免测试信息泄漏。",
    )
    add_heading_cn(doc, "3.3 异常检测模型与设计思想", 2)
    add_para(
        doc,
        "设计上同时考虑无监督与有监督两条路线。无监督方法只使用正常样本学习“正常外观”：Isolation Forest 通过随机划分隔离异常点，"
        "One-Class SVM 在核空间中估计正常区域边界，PatchPCA 用正常局部块拟合主成分并取重构误差最高的15%块作为图像分数。"
        "考虑到本题训练集同时提供了异常样本，进一步训练 Random Forest 与 RBF-SVM 作为有监督对照。"
        "最终融合模型按类别选择更有效的局部或全局异常分数，再与随机森林概率做秩平均，以兼顾局部缺陷与整体判别信息。",
    )
    add_para(
        doc,
        "阈值不在测试集上调参。无监督分数利用训练集正常/异常标签选择使 F1 最大的阈值；随机森林使用袋外概率，SVM 使用5折交叉验证概率。"
        "这样可以减少把测试集当作验证集带来的乐观偏差。",
    )
    add_heading_cn(doc, "3.4 异常检测效果评估", 2)
    rows = []
    for cat in ("hazelnut", "zipper"):
        for name, m in t2[cat]["methods"].items():
            rows.append([cat, name, fmt(m["AUROC"]), fmt(m["AUPRC"]), fmt(m["F1"]), fmt(m["Accuracy"])])
    add_table(
        doc,
        ["类别", "方法", "AUROC", "AUPRC", "F1", "准确率"],
        rows,
        "表3-1 两类图像异常检测结果",
    )
    add_figure(doc, RESULTS / "task2" / "auroc_compare.png", "图3-1 各方法 AUROC 对比")
    add_figure(doc, RESULTS / "task2" / "hazelnut_roc_score.png", "图3-2 hazelnut 的 ROC 曲线与融合分数分布")
    add_figure(doc, RESULTS / "task2" / "zipper_roc_score.png", "图3-3 zipper 的 ROC 曲线与融合分数分布")
    add_figure(doc, RESULTS / "task2" / "hazelnut_examples.png", "图3-4 hazelnut 测试样例及融合分数")
    add_para(
        doc,
        f"hazelnut 上，PatchPCA 的 AUROC 达到 {fmt(t2['hazelnut']['methods']['PatchPCA']['AUROC'])}，明显高于全局 Isolation Forest 的 "
        f"{fmt(t2['hazelnut']['methods']['IsolationForest']['AUROC'])}。这说明榛果异常主要表现为局部表面破损，全局颜色统计不足以刻画。"
        f"融合模型 AUROC 为 {fmt(t2['hazelnut']['methods']['Fusion']['AUROC'])}，F1 为 {fmt(t2['hazelnut']['methods']['Fusion']['F1'])}。"
        f"zipper 上情况相反：PatchPCA 仅有 {fmt(t2['zipper']['methods']['PatchPCA']['AUROC'])}，而 Random Forest 达到 "
        f"{fmt(t2['zipper']['methods']['RandomForest']['AUROC'])}，融合模型为 {fmt(t2['zipper']['methods']['Fusion']['AUROC'])}。"
        "拉链图像纹理高度重复，局部块统计容易把正常编织纹理当成异常；缺陷更多体现为整体结构或局部区域的模式破坏，因此全局监督特征更有效。",
    )
    add_para(
        doc,
        "图3-4中，多数明显破损样本获得较高分数，但仍有细小划痕样本分数偏低，也有个别正常样本因高光或朝向变化被抬高分数。"
        "测试集规模较小，hazelnut 仅55张、zipper 仅47张，因此 AUROC 的小数差异应谨慎解读。后续若引入预训练卷积特征或记忆库方法，有望进一步提升对细微缺陷的敏感度。",
    )

    # Task 3
    add_heading_cn(doc, "4 任务三：时间序列预测", 1)
    add_heading_cn(doc, "4.1 问题的形式化描述", 2)
    add_para(
        doc,
        "记多变量气象序列为 z_t∈R^21，目标变量为二氧化碳浓度 y_t。任务要求用过去2小时、即连续12个时间点的全部指标，预测下一时刻的 y_t。"
        "形式化地，学习函数 y_t = f(z_{t-12},...,z_{t-1})。这是一个带外生变量的单步回归问题，评价在按时间顺序留出的测试集上进行。",
    )
    add_heading_cn(doc, "4.2 数据预处理与训练/测试划分", 2)
    add_para(
        doc,
        "原始数据中，风速有1处、最大光合有效辐射有10处、二氧化碳有34处被记为-9999，共44行至少含一个缺失值。"
        "处理时先将-9999替换为缺失，再按时间顺序做线性插值，并允许两端回填。随后按时间顺序将前80%作为训练时段、后20%作为测试时段，"
        f"分界点为 {t3['train_end']}。滑动窗口在完整序列上生成，测试样本可以使用分界点之前的历史，但不能使用未来信息。"
        f"最终得到训练样本 {t3['n_train']} 条、测试样本 {t3['n_test']} 条。标准化只在训练集窗口上拟合均值和方差，再应用到测试集。",
    )
    add_figure(doc, RESULTS / "task3" / "co2_series.png", "图4-1 插值后的二氧化碳浓度序列")
    add_figure(doc, RESULTS / "task3" / "corr_bar.png", "图4-2 与二氧化碳相关性最高的气象指标")
    add_heading_cn(doc, "4.3 预测模型与设计思想", 2)
    add_para(
        doc,
        "二氧化碳序列具有很强的短时自相关，因此首先设置持续性基线：直接用窗口最后一个时刻的 CO2 作为预测。"
        "主模型采用 Ridge 回归。将12×21的窗口展平为252维向量后，Ridge 能在强相关特征上保持稳定，并且对近似线性的短时变化足够有效。"
        "对照模型包括直方图梯度提升树和多层感知机。梯度提升适合拟合非线性交互，但对平滑短时预测未必优于线性模型；"
        "多层感知机在标准化后的特征与目标上训练，用于观察非线性模型是否带来额外收益。模型选择以测试集 RMSE 为准，同时报告 MAE、MAPE 和 R²。",
    )
    add_heading_cn(doc, "4.4 预测效果评估", 2)
    rows = []
    for m in t3["metrics"]:
        rows.append([m["method"], fmt(m["MAE"]), fmt(m["RMSE"]), fmt(m["MAPE"]), fmt(m["R2"])])
    add_table(doc, ["方法", "MAE", "RMSE", "MAPE(%)", "R²"], rows, "表4-1 测试集预测误差")
    add_figure(doc, RESULTS / "task3" / "rmse_compare.png", "图4-3 各模型测试集 RMSE")
    add_figure(doc, RESULTS / "task3" / "pred_curve.png", "图4-4 Ridge 在测试集前段的预测曲线")
    add_figure(doc, RESULTS / "task3" / "pred_scatter.png", "图4-5 Ridge 预测值与真实值散点图")
    add_figure(doc, RESULTS / "task3" / "residual_hist.png", "图4-6 Ridge 残差分布")
    add_para(
        doc,
        f"持续性基线已经很强，RMSE 为 {fmt(t3['metrics'][0]['RMSE'])} ppm，说明10分钟尺度上的 CO2 变化总体平滑。"
        f"Ridge 进一步将 RMSE 降到 {fmt(t3['best_metrics']['RMSE'])} ppm，MAE 为 {fmt(t3['best_metrics']['MAE'])} ppm，"
        f"MAPE 为 {fmt(t3['best_metrics']['MAPE'])}%，R² 为 {fmt(t3['best_metrics']['R2'])}。"
        "这说明除最近时刻浓度外，过去2小时的湿度、风速和温度等变量仍提供了少量但稳定的增益。"
        "梯度提升和多层感知机没有超过 Ridge，可能因为短时预测的主导关系接近线性，复杂模型更容易拟合训练时段的局部波动。"
        "预测曲线能够跟踪主要升降趋势，但在浓度快速跃升的尖峰处仍有滞后。残差大体集中在零附近，表明模型没有明显系统偏差。",
    )

    # Task 4
    add_heading_cn(doc, "5 任务四：无监督疾病判断", 1)
    add_heading_cn(doc, "5.1 问题的形式化描述", 2)
    add_para(
        doc,
        "训练集只包含正常样本 {x_i}，测试集样本带有标签 y∈{0,1}，其中1表示患病。目标是仅根据正常样本学习正常分布或正常区域，"
        "再对测试样本给出异常分数。分数越高，越倾向于判定为患病。该设定属于单类学习/异常检测，而不是普通二分类，因为训练阶段看不到患病样本。",
    )
    add_heading_cn(doc, "5.2 无监督方法选择及理由", 2)
    add_para(
        doc,
        "甲状腺特征已经过脱敏，训练集各维均值接近0、部分维度存在长尾。患病样本若偏离正常生理范围，就会在特征空间中表现为离群点。"
        "因此选择四类互补的无监督方法：Isolation Forest 不依赖距离，适合处理不规则边界；One-Class SVM 与椭圆包络分别从核方法和稳健协方差角度估计正常区域；"
        "LOF 根据局部密度识别相对离群点；PCA 重构误差和马氏距离则提供线性子空间与全局统计基线。"
        "主方法选择 Isolation Forest，因为它对特征尺度经过标准化后较稳健，也不要求正常样本严格服从单峰高斯分布。",
    )
    add_heading_cn(doc, "5.3 模型实现与训练", 2)
    add_para(
        doc,
        "先在训练集上拟合 StandardScaler，再将同一变换用于测试集。各模型只使用训练正常样本拟合。"
        "判定阈值取训练集异常分数的95%分位数，相当于在未知患病率的前提下，允许约5%的训练正常样本被标成可疑。"
        "该阈值只由训练正常分数决定，不使用测试标签。",
    )
    add_figure(doc, RESULTS / "task4" / "feature_hist.png", "图5-1 六个脱敏特征的分布对比")
    add_figure(doc, RESULTS / "task4" / "pca_scatter.png", "图5-2 甲状腺特征的 PCA 二维投影")
    add_heading_cn(doc, "5.4 判断效果评估", 2)
    rows = []
    for m in t4["methods"]:
        rows.append(
            [
                m["method"],
                fmt(m["AUROC"]),
                fmt(m["AUPRC"]),
                fmt(m["Precision"]),
                fmt(m["Recall"]),
                fmt(m["F1"]),
            ]
        )
    add_table(
        doc,
        ["方法", "AUROC", "AUPRC", "精确率", "召回率", "F1"],
        rows,
        "表5-1 甲状腺无监督检测结果",
    )
    add_figure(doc, RESULTS / "task4" / "roc.png", "图5-3 各无监督方法的 ROC 曲线")
    add_figure(doc, RESULTS / "task4" / "method_compare.png", "图5-4 AUROC 与 AUPRC 对比")
    add_figure(doc, RESULTS / "task4" / "score_hist.png", "图5-5 Isolation Forest 异常分数分布")
    add_figure(doc, RESULTS / "task4" / "confusion.png", "图5-6 Isolation Forest 混淆矩阵")
    add_para(
        doc,
        f"测试集中患病样本仅占 {fmt(100*t4['n_test_pos']/t4['n_test'],2)}%，因此准确率容易被多数类抬高，更应关注 AUROC、AUPRC 和召回率。"
        f"Isolation Forest 取得最高 AUROC {fmt(t4['best_metrics']['AUROC'])} 和 AUPRC {fmt(t4['best_metrics']['AUPRC'])}，"
        f"召回率为 {fmt(t4['best_metrics']['Recall'])}，说明绝大多数患病样本都能被检出。"
        f"但其精确率只有 {fmt(t4['best_metrics']['Precision'])}，因为95%分位阈值会把一部分正常测试样本也判为异常。"
        "马氏距离的 F1 略高，说明该数据中相当一部分异常表现为整体偏离均值。PCA 二维图也显示，多数患病样本沿某一方向远离正常云团，但仍有部分患病点落入正常区域边缘，这构成了漏检来源。",
    )
    add_para(
        doc,
        "若实际应用更重视减少漏诊，可维持较高召回；若更重视减少误报，则应提高阈值或引入代价敏感决策。"
        "本任务没有使用测试标签选择阈值，因此报告中的工作点反映的是无监督设定下的真实可用性，而不是事后最优 F1。",
    )

    # Extension
    add_heading_cn(doc, "6 拓展作业一：跨模态异常检测", 1)
    add_heading_cn(doc, "6.1 两种模态异常检测的异同", 2)
    add_para(
        doc,
        "任务二和任务四都把“与正常规律不一致”定义为异常，也都适合先学习正常模式、再计算偏离分数。二者的差别主要在观测形式。"
        "甲状腺数据是低维表格特征，异常往往表现为若干指标同时偏离正常范围，全局统计模型已经足够有效。"
        "工业图像则是高维空间信号，异常可能只占据很小区域，例如榛果表面的一道划痕；若只提取全局平均特征，局部缺陷会被背景和正常纹理淹没。",
    )
    add_heading_cn(doc, "6.2 统一框架", 2)
    add_para(
        doc,
        "可以构造统一框架，但不能指望同一种原始特征同时适配所有模态。统一的是处理流程，而不是原始输入："
        "第一步按模态提取特征，表格数据直接使用标准化后的指标，图像则提取全局或局部视觉特征；"
        "第二步只用正常样本估计正常模式，例如 Isolation Forest、One-Class SVM 或 PCA 子空间；"
        "第三步计算查询样本相对正常模式的偏离分数；第四步用正常分数的分位数或业务代价确定阈值。"
        "在这一框架下，分类器、密度模型和重构模型都可以互换，差别只体现在特征提取器。",
    )
    add_figure(doc, RESULTS / "extension" / "crossmodal_auroc.png", "图6-1 统一框架在表格模态与图像模态上的 AUROC")
    add_para(
        doc,
        f"实验上，同一组 Isolation Forest、One-Class SVM 和 PCA 重构方法直接作用于甲状腺特征时，AUROC 均超过0.97，"
        f"其中 Isolation Forest 为 {fmt(ext['tabular']['IsolationForest']['AUROC'])}。"
        f"把同样的全局流程用于图像后，zipper 上 PCA 重构的 AUROC 可达 {fmt(ext['image']['zipper']['PCA-Recon']['AUROC'])}，"
        f"但 hazelnut 上全局方法明显下降，而局部 PatchPCA 仍能达到 {fmt(ext['image']['hazelnut']['PatchPCA']['AUROC'])}。"
        "因此，跨模态统一是可行的，前提是允许模态相关的特征提取；若强制所有模态共享同一种全局向量表示，图像局部异常会成为主要失败来源。",
    )
    add_para(
        doc,
        "如果进一步追求更强的统一性，可以把图像先编码为深度特征或局部块特征集合，再送入与表格数据相同的单类模型。"
        "此时统一的是后端异常评分器，前端仍然保留模态适配层。这比声称存在一个完全不依赖模态的检测器更符合实际。",
    )

    add_heading_cn(doc, "7 总结", 1)
    add_para(
        doc,
        "本报告完成了图像聚类、图像异常检测、二氧化碳浓度预测和无监督疾病判断四项任务，并讨论了跨模态异常检测。"
        "实验表明，合适的特征表示往往比更换聚类或检测算法更关键：任务一在联合颜色纹理特征上即可完全分开六类图像；"
        "任务二中 hazelnut 依赖局部重构，zipper 更依赖全局判别；任务三中强自相关使线性模型已经足够有效；"
        "任务四中多种单类模型都能取得很高的排序性能，但阈值选择会显著影响精确率与召回率的折中。"
        "后续改进方向包括引入预训练视觉特征、对预测尖峰做专门建模，以及在疾病判断中结合代价敏感阈值。",
    )

    add_heading_cn(doc, "参考文献", 1)
    refs = [
        "[1] MacQueen J. Some methods for classification and analysis of multivariate observations. Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability, 1967.",
        "[2] Liu F T, Ting K M, Zhou Z H. Isolation Forest. ICDM, 2008.",
        "[3] Schölkopf B, Platt J C, Shawe-Taylor J, et al. Estimating the support of a high-dimensional distribution. Neural Computation, 2001.",
        "[4] Breunig M M, Kriegel H P, Ng R T, Sander J. LOF: Identifying density-based local outliers. SIGMOD, 2000.",
        "[5] Chandola V, Banerjee A, Kumar V. Anomaly detection: A survey. ACM Computing Surveys, 2009.",
        "[6] Bergmann P, Fauser M, Sattlegger D, Steger C. MVTec AD — A comprehensive real-world dataset for unsupervised anomaly detection. CVPR, 2019.",
        "[7] Hyndman R J, Athanasopoulos G. Forecasting: Principles and Practice. OTexts, 2021.",
        "[8] Hotelling H. Analysis of a complex of statistical variables into principal components. Journal of Educational Psychology, 1933.",
    ]
    for r in refs:
        add_para(doc, r, first_line=False, size=10.5)

    REPORT.mkdir(parents=True, exist_ok=True)
    out = REPORT / "数据挖掘导论课程报告.docx"
    doc.save(out)
    return out


def build_division() -> Path:
    doc = Document()
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("小组分工明细表")
    set_run_font(run, "黑体", "Times New Roman", 16, bold=True)
    add_para(doc, "课程：数据挖掘导论2026课程大作业", first_line=False)
    add_para(doc, "说明：本小组仅有一名成员，全部任务由程子涵独立完成。", first_line=False)
    add_table(
        doc,
        ["姓名", "学号", "主要工作", "工作量占比"],
        [
            ["程子涵", "24371407", "任务1–4实现、拓展一、实验分析、报告与代码整理", "100%"],
        ],
        "表1 分工明细",
    )
    add_para(doc, "本人确认以上分工情况属实。", first_line=False)
    add_para(doc, "签名：程子涵", first_line=False)
    out = REPORT / "小组分工明细表.docx"
    doc.save(out)
    return out


def docx_to_pdf(docx_path: Path, pdf_path: Path) -> None:
    import win32com.client

    word = win32com.client.Dispatch("Word.Application")
    word.Visible = False
    try:
        doc = word.Documents.Open(str(docx_path))
        doc.SaveAs(str(pdf_path), FileFormat=17)
        doc.Close(False)
    finally:
        try:
            word.Quit()
        except Exception:
            pass


def main() -> None:
    report_docx = build_report()
    division_docx = build_division()
    report_pdf = REPORT / "数据挖掘导论课程报告.pdf"
    division_pdf = REPORT / "小组分工明细表.pdf"
    docx_to_pdf(report_docx, report_pdf)
    docx_to_pdf(division_docx, division_pdf)
    print("wrote", report_pdf)
    print("wrote", division_pdf)


if __name__ == "__main__":
    main()
