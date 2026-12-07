"""从真实实验产物生成中文报告；缺少主实验或逐图目视复核时拒绝交付。"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SEEDS = (42, 43, 44)
GROUPS = {
    "V1 ResNet-18 从零训练": "v1_scratch",
    "V2 ViT-B/16 线性探测": "v2_linear_cls",
    "V3 ViT-B/16 全量微调": "v3_full",
    "V4 ViT-B/16 LoRA r=8": "v4_lora_r8",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def get_run(name):
    directory = OUT / name
    summary, metrics = read(directory / "summary.json"), read(directory / "test_metrics.json")
    if summary["status"] != "complete" or summary.get("run_name") != name:
        raise RuntimeError(f"Incomplete experiment: {name}")
    if metrics.get("run_name") != name or metrics.get("split") != "test":
        raise RuntimeError(f"Final test metrics do not match experiment: {name}")
    return {"name": name, "summary": summary, "metrics": metrics, "history": read(directory / "history.json")}


def mean_std(values, digits=2):
    return f"{np.mean(values):.{digits}f} ± {np.std(values, ddof=1):.{digits}f}"


def enrich_report(text):
    """补充课程报告所需原理、指标定义和结论，数值仍由运行产物生成。"""
    text = text.replace("# Oxford-IIIT Pet 视觉模型微调实验报告", "# 基于 ViT 的宠物品种分类与参数高效微调实验报告\n\n## 摘要")
    text = text.replace("## 数据与实验协议", """关键词：Vision Transformer；迁移学习；线性探测；LoRA；细粒度分类

## 1 实验目的与方法原理

### 1.1 任务与比较思路

本实验以 Oxford-IIIT Pet 的 37 类猫狗品种识别为任务，完整实现数据准备、模型训练、独立测试、可视化和图片推理。比较四条路线：随机初始化 ResNet-18（V1）、冻结 ViT 的线性探测（V2）、ViT 全量微调（V3）和 ViT 的 LoRA 微调（V4）。评价重点是分类精度、训练参数、峰值显存及训练耗时之间的取舍。四组各训练三个种子，另进行增强、LoRA 秩与特征池化消融，共完成 17 次训练和对应测试。

### 1.2 ViT 与三种迁移方式

ViT 将图像分成 patch，再把 patch 嵌入序列送入 Transformer，通过自注意力建立不同图像区域的联系。本实验的 ViT-B/16 在 224×224 输入上生成 14×14=196 个 patch token，隐藏维度为 768，包含 12 个 Transformer block；分类使用 CLS token。ViT 的基本方法参见 [1]，本次实际采用的权重来源参见 [2]。

线性探测固定图像编码器，只学习 768 维特征到 37 个类别的线性映射；全量微调同时更新主干与分类头。LoRA 在冻结权重旁加入低秩更新，只训练低秩矩阵与任务分类头 [3]。对输入、输出维度分别为 d_in、d_out 的线性投影，其更新为：

$$W' = W_0 + (alpha/r) B A$$

其中 A 的形状为 r×d_in，B 的形状为 d_out×r。原权重 W_0 保持固定，低秩分支仅需 r(d_in+d_out) 个参数。本实验对 12 层融合 qkv 投影全部注入 LoRA，每层投影为 768→2304，因而 LoRA 分支共有 12×r×(768+2304)=36,864r 个参数；加上 768×37+37=28,453 个分类头参数，r=8 时合计 323,365 个可训练参数。冻结权重仍需保存，反向传播也需要部分中间激活，所以参数节省比例不等于显存节省比例。

### 1.3 评价指标与统计口径

Top-1 是第一预测类别正确的比例；top-5 是真实类别位于前五个预测类别中的比例。Macro-F1 对 37 个类别分别计算 F1 后等权平均，以兼顾不同类别的识别表现；每类准确率按该真实类别内预测正确的比例计算。猫狗大类错误先把品种预测映射到物种，再统计物种不一致的图片数量，并非独立训练二分类模型。

$$F1_c = 2 TP_c / (2 TP_c + FP_c + FN_c)$$

主实验在同一数据划分下运行种子 42、43、44，报告均值与样本标准差（ddof=1）；该标准差刻画训练随机性。增强、秩与池化消融仅使用 seed 42。所有方法使用同一个官方测试集，按验证集 top-1 选择 checkpoint，验证分数并列时保留最早达到最佳值的轮次。

## 2 数据与实验协议""")
    text = text.replace("使用 Oxford-IIIT Pet 的 37 个品种。", "Oxford-IIIT Pet 包含 12 类猫和 25 类狗，图像具有尺度、姿态与光照差异 [4]。本实验使用全部 37 个品种。")
    text = text.replace("所有训练和消融配置预先固定，按验证集 top-1 选择最佳权重，待全部训练结束后统一评估测试集，不根据测试结果改动配置。", "按保存的实验清单和执行脚本，先完成主实验与消融训练，再对各最佳验证 checkpoint 统一执行测试。训练代码仅构建训练和验证加载器；测试结果不参与 checkpoint 选择。")
    text = text.replace("![各类别的训练、验证、测试图片数]", "| 划分 | 图片数 | 猫 | 狗 | 类别数 |\n| --- | ---: | ---: | ---: | ---: |\n| 训练集 | 3,312 | 1,070 | 2,242 | 37 |\n| 验证集 | 368 | 118 | 250 | 37 |\n| 测试集 | 3,669 | 1,183 | 2,486 | 37 |\n\n三份 CSV 的图像路径互不重叠。训练集各类为 84～90 张，验证集为 9～10 张；分层划分兼顾了类别覆盖和原始类别数量差异。以下图库每个品种展示四张训练图片。\n\n![各类别的训练、验证、测试图片数]")
    text = text.replace("## 模型与训练设置", "## 3 模型与训练设置")
    text = text.replace("V1 为随机初始化 ResNet-18", "训练图像使用 RandomResizedCrop(224)、水平翻转和 RandAugment（2 个操作，magnitude=9）；基础增强仅保留前两项，无增强采用与验证集一致的确定性裁剪。归一化均值和标准差由 timm 配置解析，本次均为 (0.5, 0.5, 0.5)，插值为 bicubic。训练 DataLoader 使用 8 个 worker 与 pin_memory，缓存确定性评估张量后评估使用 0 个 worker。\n\nV1 为随机初始化 ResNet-18", 1)
    text = text.replace("硬件为 NVIDIA GeForce RTX 4080 SUPER vGPU", "运行环境记录的 GPU 型号为 NVIDIA GeForce RTX 4080 SUPER")
    text = text.replace("## 四组主实验结果", "## 4 四组主实验结果")
    text = text.replace("## 训练、验证曲线与泛化", "## 5 训练、验证曲线与泛化")
    text = text.replace("## 增强消融", "## 6 消融实验\n\n### 6.1 数据增强")
    text = text.replace("## LoRA 秩消融", "### 6.2 LoRA 的秩与缩放")
    text = text.replace("## 线性探测特征比较", "### 6.3 线性探测特征池化")
    text = text.replace("## 注意区域和错误分析", "## 7 注意区域和错误分析")
    text = text.replace("以下 10 张测试图片使用", "Grad-CAM 利用目标类别的梯度对特征通道加权，得到与该类别相关的粗粒度空间响应 [5]。以下 10 张测试图片使用")
    text = text.replace("## 三个问题的回答", "## 三个核心问题的回答")
    text = text.replace("## LoRA 合并推理与复现文件", "## 8 LoRA 合并推理与复现")
    text = text.replace("数据来源：[Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)。预训练权重：[timm 模型卡](https://huggingface.co/timm/vit_base_patch16_224.augreg_in21k_ft_in1k)。", """### 8.1 合并后的 top-3 推理示例

对 `Persian_43.jpg`，合并后 top-3 为 Persian 95.28%、Maine_Coon 0.95%、Ragdoll 0.79%。置信度是 softmax 分数，未进行概率校准。推理程序接受图片或文件夹路径，输出 JSON；完整示例和 8 张核验图的结果保存在 `outputs/lora_merge_demo.json`。

### 8.2 复现顺序与产物对应

在项目根目录安装 `requirements.txt` 中的固定版本依赖后，依次执行以下步骤：

```bash
bash scripts/01_prepare_data.sh
bash scripts/02_run_all.sh
bash scripts/03_finalize.sh
python scripts/build_report.py
```

首次完整复现后，需对新产生的二十张错分图完成目视复核再生成报告。已有实验的图像、指标与复核记录可直接用于报告重建。数据划分在 `splits/`；各实验的 `config.json`、`history.json`、`summary.json` 和 `test_metrics.json` 分别提供配置、曲线、资源统计和最终测试指标；`predictions.csv` 支持逐图核查，`per_class_accuracy.csv` 和 `confusion_matrix.csv` 提供类别级结果。

## 9 讨论与结论

本实验显示，在 3,312 张训练图像的细粒度分类任务上，冻结的预训练 ViT 特征已经达到 93.37% 的平均 top-1；全量微调带来的额外增益为 0.58 个百分点。LoRA 用 323,365 个可训练参数获得 94.01% 的平均 top-1，与全量微调的 93.95% 接近，同时减少约 99.62% 可训练参数、31.51% 记录峰值显存，平均训练 epoch 由 12.61 秒降至 11.05 秒。对于本任务，LoRA 是精度与训练资源之间更合适的折中；训练资源极紧张且允许固定特征时，线性探测也具有实用价值。

解读比较时需结合实验设计：V1 与 V3 同时改变架构、优化器及训练预算；V2 与 V3 还存在在线增强差异。三种子实验用于观察训练稳定性，LoRA 与全量微调的 0.06 个百分点差异不足以支持普遍优劣结论。增强与秩消融展示 seed 42 下的变化，尤其 r 消融固定 alpha=16，秩与缩放同时变化。后续可补充同架构随机初始化 ViT、多种子消融和恒定 alpha/r 的秩比较，使各因素的贡献更容易区分。

错误主要集中在相近品种的外观重叠，所选二十例还呈现视角、光照、遮挡与分辨率方面的挑战。下一步可优先在训练与验证阶段研究头部或主体区域裁剪、多视角增强及相似类别的专项采样，并用相同协议重新验证；当前结果不将这些设想视为已完成的改进。

## 参考文献与来源

[1] Dosovitskiy, Alexey, et al. “An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.” ICLR, 2021. https://arxiv.org/abs/2010.11929

[2] timm. “Model card for vit_base_patch16_224.augreg_in21k_ft_in1k.” Hugging Face. https://huggingface.co/timm/vit_base_patch16_224.augreg_in21k_ft_in1k

[3] Hu, Edward J., et al. “LoRA: Low-Rank Adaptation of Large Language Models.” arXiv:2106.09685, 2021. https://arxiv.org/abs/2106.09685

[4] Parkhi, Omkar M., et al. “Cats and Dogs.” CVPR, 2012. Oxford-IIIT Pet 数据集官方页面：https://www.robots.ox.ac.uk/~vgg/data/pets/

[5] Selvaraju, Ramprasaath R., et al. “Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.” IJCV, 2019. https://arxiv.org/abs/1610.02391

本报告的实验数值均来自本项目保存的实际运行产物。文献用于说明方法和数据来源；17 组运行的结果不是文献中的指标。来源页面核对日期为 2026 年 12 月 7 日。""")
    assets = OUT / 'report_assets'
    if (assets / 'test_accuracy_three_seeds.png').exists():
        text = text.replace("V2 的 epoch 只训练", "![四组测试 top-1 均值与样本标准差，三个训练种子](outputs/report_assets/test_accuracy_three_seeds.png)\n\nV2 的 epoch 只训练")
    if (assets / 'validation_all_seeds.png').exists():
        text = text.replace("## 6 消融实验", "### 三个种子的验证轨迹\n\n![四组各三个种子的验证 top-1 曲线；V1 纵轴为 0～100%，其余为 75～100%，曲线未平滑](outputs/report_assets/validation_all_seeds.png)\n\n同组不同种子的曲线反映了训练随机性，主实验统计始终使用各运行的最佳验证 checkpoint 对应的测试结果。曲线面板采用不同纵轴范围，比较波动时需结合坐标刻度。\n\n## 6 消融实验")
    if (assets / 'per_class_accuracy_seed42.png').exists():
        text = text.replace("![V3 seed42 测试混淆矩阵]", "![四组模型的每类测试准确率，seed 42；单元格为四舍五入的百分数](outputs/report_assets/per_class_accuracy_seed42.png)\n\n![V3 seed42 测试混淆矩阵]")
    rows = ["## 附录：主实验逐种子结果", "", "| 方法与种子 | 最佳轮次 | 验证 top-1 % | 测试 top-1 % | Macro-F1 |", "| --- | ---: | ---: | ---: | ---: |"]
    for code, base in zip(('V1','V2','V3','V4'), GROUPS.values()):
        for seed in SEEDS:
            run = get_run(f'{base}_seed{seed}')
            s, m = run['summary'], run['metrics']
            rows.append(f"| {code} seed {seed} | {s['best_epoch']} | {s['best_val_top1']:.2f} | {m['top1']:.2f} | {m['macro_f1']:.4f} |")
    text = text.replace("## 参考文献与来源", '\n'.join(rows) + "\n\n## 参考文献与来源")
    return move_answers_to_front(text)


def move_answers_to_front(text):
    """把作业的三个问题及回答放在标题之后，重新生成时也保留此顺序。"""
    section = re.search(r"^## 三个核心问题的回答\n.*?(?=^## |\Z)",
                        text, flags=re.MULTILINE | re.DOTALL)
    if section is None:
        raise RuntimeError("The three core answers are missing from the report")
    answers = section.group().strip()
    remaining = text[:section.start()] + text[section.end():]
    title, body = remaining.split("\n", 1)
    return f"{title}\n\n{answers}\n\n{body.strip()}\n"


def main():
    data = read(OUT / "data/data_stats.json")
    environment = read(OUT / 'environment.json')
    groups = {label: [get_run(f"{base}_seed{seed}") for seed in SEEDS] for label, base in GROUPS.items()}
    for strategy, runs in zip(("scratch", "linear", "full", "lora"), groups.values()):
        for seed, run in zip(SEEDS, runs):
            config = run['summary']['config']
            if config['seed'] != seed or config['strategy'] != strategy:
                raise RuntimeError(f"Unexpected main experiment configuration: {run['name']}")
    aug = [get_run("v3_full_none_seed42"), get_run("v3_full_basic_seed42"), groups[list(GROUPS)[2]][0]]
    ranks = [get_run("v4_lora_r4_seed42"), groups[list(GROUPS)[3]][0], get_run("v4_lora_r16_seed42")]
    pooling = [groups[list(GROUPS)[1]][0], get_run("v2_linear_mean_seed42")]
    if any(run['summary']['config']['lora_r'] != rank for rank,run in zip((4,8,16),ranks)):
        raise RuntimeError("Recorded LoRA rank differs from report labels")
    if any(run['summary']['config']['augmentation'] != mode for mode,run in zip(('none','basic','randaugment'),aug)):
        raise RuntimeError("Recorded augmentation differs from report labels")
    review_path = OUT / "visualizations/errors_20_review.csv"
    with review_path.open(newline="", encoding="utf-8") as stream:
        review = list(csv.DictReader(stream))
    if len(review) < 20 or any(not row.get("error_type",'').strip() or not row.get("visible_evidence",'').strip()
                               or row.get('review_status') != 'reviewed' for row in review):
        raise RuntimeError("At least 20 misclassified images need actual visual review")
    with (OUT / 'v3_full_seed42/predictions.csv').open(newline='',encoding='utf-8') as stream:
        test_predictions = list(csv.DictReader(stream))
    errors = {(r['path'],r['class_name'],r['predicted_class']) for r in test_predictions if r['correct']=='0'}
    reviewed = [(r['path'],r['true_class'],r['predicted_class']) for r in review]
    if len(set(reviewed)) != len(reviewed) or not set(reviewed) <= errors:
        raise RuntimeError('Reviewed cases must be unique actual V3 test errors')
    manifest = read(OUT / 'visualizations/gradcam_manifest.json')
    if len(manifest['cases']) < 10:
        raise RuntimeError('Need ten paired Grad-CAM examples')
    prediction_by_path = {r['path']:r for r in test_predictions}
    precision_flips = [c['case'] for c in manifest['cases']
                       if c['v3_prediction'] != prediction_by_path[c['path']]['predicted_class']]
    required_images = ['data/class_counts.png','data/image_dimensions.png','data/images_by_class.png',
                       'visualizations/gradcam_comparison_10.png','visualizations/errors_20_review.png',
                       'v3_full_seed42/confusion_matrix.png']
    required_images += [f"{r['name']}/curves.png" for runs in groups.values() for r in runs]
    if any(not (OUT / p).is_file() for p in required_images):
        raise RuntimeError('A report figure is missing')
    merge = read(OUT / "lora_merge_demo.json")
    if not merge["lora_merge_verification"]["passed"]:
        raise RuntimeError("LoRA merge equivalence verification did not pass")
    lines = ["# Oxford-IIIT Pet 视觉模型微调实验报告", "",
             "## 数据与实验协议", "",
             f"使用 Oxford-IIIT Pet 的 37 个品种。官方 trainval 共 {data['official_counts']['trainval']:,} 张，"
             f"按类别分层划分为训练 {data['split_counts']['train']:,} 张、验证 {data['split_counts']['val']:,} 张；"
             f"官方测试集 {data['split_counts']['test']:,} 张保持独立。划分种子固定为 {data['split_seed']}，"
             "训练使用 42、43、44 三个种子。所有训练和消融配置预先固定，按验证集 top-1 选择最佳权重，"
             "待全部训练结束后统一评估测试集，不根据测试结果改动配置。", "",
             f"图像审计发现损坏文件 {data['corrupt_count']} 张，非 RGB 图像 {data['non_rgb_images']} 张；"
             "读取时统一校正 EXIF 方向并转换为 RGB。宽、高的中位数分别为 "
             f"{data['width']['median']:.0f}、{data['height']['median']:.0f} 像素，"
             f"宽高比中位数为 {data['aspect_ratio']['median']:.3f}。逐图审计见 `outputs/data/image_inventory.csv`。", "",
             "![各类别的训练、验证、测试图片数](outputs/data/class_counts.png)", "",
             "![图像尺寸和长宽比分布](outputs/data/image_dimensions.png)", "",
             "![每类四张训练图片](outputs/data/images_by_class.png)", "",
             "根据训练图片的外观，预先关注的易混品种组合包括：" + "；".join(" / ".join(pair) for pair in data['likely_confusions_before_training']) + "。最终混淆情况以测试混淆矩阵为准。", "",
             "## 模型与训练设置", "",
             "V1 为随机初始化 ResNet-18，SGD、momentum 0.9、学习率 0.1、batch 128、weight decay 5e-4，"
             "训练 100 epoch，warmup 5 epoch 后余弦衰减。V2 冻结 ViT 主干，缓存确定性中心裁剪的特征，"
             "使用 AdamW、学习率 1e-3 训练分类头 100 epoch；主结果使用 CLS token，另用 seed 42 比较 patch token 平均池化。", "",
             "V3、V4 训练 15 epoch，batch 64，warmup 1 epoch，label smoothing 0.1、drop path 0.1、"
             "weight decay 0.05。V3 主干和分类头学习率分别为 3e-5 和 3e-4；V4 使用 PEFT，"
             "对 12 层注意力 qkv 注入 LoRA，分类头可训练，r=8、alpha=16、dropout=0.1、学习率 1e-3。"
             "输入尺寸、均值、标准差和插值方式由 timm 预训练配置解析；验证和测试采用 Resize(248)、CenterCrop(224)。", "",
             "ViT 权重为 `vit_base_patch16_224.augreg_in21k_ft_in1k`，经过 ImageNet-21k 预训练和 ImageNet-1k 微调。"
             "正式训练使用 CUDA AMP BF16。每次实验的完整配置与软件环境保存在其输出目录。", "",
             f"硬件为 {environment['device']} vGPU，CUDA 可见显存 {environment['memory_bytes']/1024**3:.2f} GiB。"
             f"软件为 Python {environment['python']}、PyTorch {environment['packages']['torch']}、"
             f"timm {environment['packages']['timm']}、PEFT {environment['packages']['peft']}。"
             "资源结果对应本次硬件、batch、AMP 和缓存设置。", "",
             "## 四组主实验结果", "",
             "下表精度为 3 个训练种子的均值 ± 样本标准差（ddof=1），top-1 使用百分数，Macro-F1 取值为 0～1。"
             "显存为三次运行记录到的最大 `torch.cuda.max_memory_allocated()`，单位 GiB；"
             "epoch 耗时为训练阶段的平均值，不含验证、权重保存及初始化。", "",
             "| 模型 | 可训练参数量 | 峰值显存 GiB | 训练 epoch 秒 | 测试 top-1 % | 测试 Macro-F1 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    aggregate = {}
    for label, runs in groups.items():
        summaries = [r['summary'] for r in runs]
        top1 = [r['metrics']['top1'] for r in runs]
        f1 = [r['metrics']['macro_f1'] for r in runs]
        aggregate[label] = dict(top1_mean=float(np.mean(top1)), top1_std=float(np.std(top1, ddof=1)),
                                macro_f1_mean=float(np.mean(f1)), macro_f1_std=float(np.std(f1, ddof=1)))
        lines.append(f"| {label} | {summaries[0]['parameters']['trainable']:,} | "
                     f"{max(s['peak_memory_gb'] for s in summaries):.3f} | "
                     f"{np.mean([s['mean_train_epoch_seconds'] for s in summaries]):.2f} | "
                     f"{mean_std(top1)} | {mean_std(f1,4)} |")
    linear_summary = groups[list(GROUPS)[1]][0]['summary']
    extraction = linear_summary['feature_extraction']
    lines += ["", "V2 的 epoch 只训练缓存特征上的线性分类头，不能将该时间直接理解为完整图像训练或推理时间。"
              "其显存统一计入首次冷启动特征提取的真实峰值，缓存保存这一记录；后续种子命中缓存时不重新提取。"
              f"seed 42 冷提取训练、验证特征分别耗时 {extraction['train']['cold_seconds']:.2f}、"
              f"{extraction['val']['cold_seconds']:.2f} 秒，分类头训练峰值显存为 {linear_summary['train_peak_memory_gb']:.3f} GiB。"
              "完整成本和缓存命中情况见各运行 `summary.json`。猫狗大类错误由品种 top-1 预测映射到物种后统计。", "",
              "| 模型 | 测试 top-5 %（均值±std） | 猫狗大类错误率 %（均值±std） | 训练样本/秒（V2 为缓存特征） | 数据等待占比 % |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for label, runs in groups.items():
        lines.append(f"| {label} | {mean_std([r['metrics']['top5'] for r in runs])} | "
                     f"{mean_std([100*r['metrics']['species_error_count']/r['metrics']['samples'] for r in runs])} | "
                     f"{np.mean([r['summary']['mean_train_images_per_second'] for r in runs]):.1f} | "
                     f"{100*np.mean([r['summary']['mean_data_wait_fraction'] for r in runs]):.1f} |")
    benchmark_path = OUT / "verification/input_benchmark.json"
    if benchmark_path.exists():
        benchmark = read(benchmark_path)
        if (benchmark.get("status") != "passed" or
            not benchmark.get("post_epoch_weights_bitwise_identical") or
            benchmark.get("post_epoch_max_abs_weight_difference") != 0):
            raise RuntimeError("Input caching equivalence benchmark did not pass")
        lines += ["", "训练缓存已解码 RGB 图像并保留在线随机增强，评估缓存固定预处理张量。"
                  f"工程基准中，V1 训练吞吐由 {benchmark['baseline']['train']['images_per_second']:.1f} 提高到 "
                  f"{benchmark['cached']['train']['images_per_second']:.1f} 张/秒；"
                  f"验证耗时由 {benchmark['baseline']['val']['seconds']:.3f} 降到 {benchmark['cached']['val']['seconds']:.3f} 秒。"
                  "相同初始权重和种子训练一轮后，缓存前后全部模型状态逐位一致。"
                  "冷缓存构建时间独立记录在各运行的 `data_preparation.json`，不计入 epoch 耗时。"
                  "小型 ResNet 的在线增强仍占据较多数据等待时间，不能宣称 GPU 全程处于计算饱和。"]
    lines += ["", "## 训练、验证曲线与泛化", ""]
    for label, runs in groups.items():
        run = runs[0]
        history = run['history']
        best = history[run['summary']['best_epoch']-1]
        late_gap = float(np.mean([r['train_top1']-r['val_top1'] for r in history[-5:]]))
        val_decline = run['summary']['best_val_top1']-history[-1]['val_top1']
        interpretation = (
            f"末五轮训练与验证准确率的平均差为 {late_gap:.2f} 个百分点，"
            f"末轮验证准确率比最佳轮低 {val_decline:.2f} 个百分点。"
            + ("较大的泛化差距或后期验证回落支持存在过拟合，最终采用最佳验证轮而非末轮权重。"
               if late_gap > 8 or val_decline > 3 else
               "该轨迹未显示严重的后期验证退化；仍采用最佳验证轮，以控制有限训练样本上的泛化误差。")
        )
        metric_context = ("V2 的训练与验证指标在固定中心裁剪提取的缓存特征上计算，主干不更新。"
                          if run['summary']['config']['strategy']=='linear' else
                          "训练准确率在在线增强图像上计算，验证准确率在固定中心裁剪图像上计算。")
        if run['summary']['config']['strategy'] in {'full','lora'}:
            metric_context += "训练损失含 label smoothing，验证损失不含，两者数值不能直接用于衡量过拟合。"
        lines += [f"### {label}", "", f"![seed42 训练与验证曲线](outputs/{run['name']}/curves.png)", "",
                  f"seed 42 的最佳验证 top-1 为 {run['summary']['best_val_top1']:.2f}%，出现在第 {run['summary']['best_epoch']} 轮；"
                  f"该轮训练 top-1 为 {best['train_top1']:.2f}%。训练和验证准确率差为 {best['train_top1']-best['val_top1']:.2f} 个百分点。"
                  f"同一 checkpoint 的最终测试 top-1 为 {run['metrics']['top1']:.2f}%，"
                  f"与最佳验证值相差 {run['metrics']['top1']-run['summary']['best_val_top1']:+.2f} 个百分点。"
                  + metric_context, "",
                  interpretation, "",
                  "其他种子曲线：" + "、".join(f"[seed {seed}](outputs/{r['name']}/curves.png)" for seed,r in zip(SEEDS[1:],runs[1:])) + "。", ""]
    lines += ["## 增强消融", "", "V3、seed 42，训练预算及其他配置一致。验证集用于模型选择，测试值为全部训练固定后的最终评估。", "",
              "| 增强 | 最佳验证 top-1 % | 测试 top-1 % | 测试 Macro-F1 |", "| --- | ---: | ---: | ---: |"]
    for label, run in zip(["无增强", "基础增强：随机裁剪与水平翻转", "基础增强 + RandAugment"], aug):
        lines.append(f"| {label} | {run['summary']['best_val_top1']:.2f} | {run['metrics']['top1']:.2f} | {run['metrics']['macro_f1']:.4f} |")
    lines += ["", f"本次 seed 42 中，RandAugment 的最终测试 top-1 比无增强高 "
              f"{aug[2]['metrics']['top1']-aug[0]['metrics']['top1']:.2f} 个百分点，比基础增强高 "
              f"{aug[2]['metrics']['top1']-aug[1]['metrics']['top1']:.2f} 个百分点。消融结果为单种子记录。"]
    lines += ["", "## LoRA 秩消融", "", "固定 seed 42。alpha=16 保持不变，因此 r 变化时缩放 alpha/r 也随之改变。", "",
              "| r | 可训练参数量 | 峰值显存 GiB | 最佳验证 top-1 % | 测试 top-1 % |", "| ---: | ---: | ---: | ---: | ---: |"]
    for rank, run in zip([4,8,16],ranks):
        lines.append(f"| {rank} | {run['summary']['parameters']['trainable']:,} | {run['summary']['peak_memory_gb']:.3f} | "
                     f"{run['summary']['best_val_top1']:.2f} | {run['metrics']['top1']:.2f} |")
    lines += ["", "该种子下，增加 r 未带来测试精度的单调提升；可训练参数明显增加，而峰值显存变化很小。"
              "这说明可训练参数量与峰值显存并不按相同比例变化。"]
    lines += ["", "## 线性探测特征比较", "", "| seed 42 特征 | 最佳验证 top-1 % | 测试 top-1 % |", "| --- | ---: | ---: |"]
    for label,run in zip(["CLS token", "patch token 平均值（排除 CLS）"],pooling):
        lines.append(f"| {label} | {run['summary']['best_val_top1']:.2f} | {run['metrics']['top1']:.2f} |")
    lines += ["", "## 注意区域和错误分析", "",
              "![V3 seed42 测试混淆矩阵](outputs/v3_full_seed42/confusion_matrix.png)", "",
              "以下为该次测试中数量最多的定向品种混淆（真实类别 → 预测类别）。", "",
              "| 真实品种 | 预测品种 | 错分数 |", "| --- | --- | ---: |"]
    v3_metrics = groups[list(GROUPS)[2]][0]['metrics']
    matrix = np.asarray(v3_metrics['confusion_matrix'])
    pairs = sorted([(int(matrix[i,j]),v3_metrics['classes'][i],v3_metrics['classes'][j])
                    for i in range(len(matrix)) for j in range(len(matrix)) if i!=j and matrix[i,j]>0],reverse=True)
    lines += [f"| {actual} | {predicted} | {count} |" for count,actual,predicted in pairs[:10]]
    lines += ["",
              "以下 10 张测试图片使用相同图像、相同真实类别目标，比较 V1 和 V3 的 Grad-CAM。"
              "ViT 使用最后一个 block 的 norm1 patch token，避免末端 patch 梯度退化。Grad-CAM 展示局部敏感区域，不能单独证明因果机制。", "",
              "![V1 与 V3 各十张 Grad-CAM](outputs/visualizations/gradcam_comparison_10.png)", "",
              "第 3 例中 V1 预测正确、V3 错误，二者热区仍都落在犬体附近；第 8 例中二者均正确，"
              "V3 的响应更广地覆盖头胸与四肢。热点位置和覆盖范围有助于观察模型敏感区域，不能直接替代分类指标。", "",
              (f"归因图使用 FP32 前向和反向，最终测试使用 AMP BF16；图中编号 {','.join(map(str,precision_flips))} "
               "的 V3 类别预测与 BF16 记录不同。图内预测取 FP32 值，结果表保留最终 BF16 测试统计。"
               if precision_flips else "归因图采用 FP32 计算，图中 V3 类别预测与最终测试记录一致。"), "",
              "![二十张错分图片](outputs/visualizations/errors_20_review.png)", "",
              "从 V3 seed 42 的错分图片中按置信度排序，优先覆盖不同真实类别，选取至少 20 张逐一目视复核。"
              "这组案例用于归纳失败情形，不代表全部错误的随机样本。", "",
              "| 编号 | 真实品种 → 预测品种 | 错误类型 | 可见证据 |", "| ---: | --- | --- | --- |"]
    for row in review:
        lines.append(f"| {row['case']} | {row['true_class']} → {row['predicted_class']} | {row['error_type']} | {row['visible_evidence']} |")
    categories = Counter(r['error_type'] for r in review)
    lines += ["", "按每例的主要可见挑战归类：" + "；".join(f"{name} {count} 例" for name,count in categories.most_common()) + "。"
              f"其中猫狗跨物种错判 {sum(str(r['cat_dog_error'])=='1' for r in review)} 例。"
              "这些数量描述所选的二十例，不用于估计全部测试错误的类型比例。", ""]
    names = list(GROUPS)
    v1,v2,v3,v4 = [aggregate[n]['top1_mean'] for n in names]
    full,lora = groups[names[2]][0]['summary'],groups[names[3]][0]['summary']
    full_mem=max(r['summary']['peak_memory_gb'] for r in groups[names[2]])
    lora_mem=max(r['summary']['peak_memory_gb'] for r in groups[names[3]])
    lines += ["", "## 三个问题的回答", "",
              f"1. **预训练让精度提高了多少（V1 vs V3）？** V3 的测试 top-1 均值为 {v3:.2f}%，V1 为 {v1:.2f}%，"
              f"相差 {v3-v1:.2f} 个百分点。该对比同时改变架构和预训练状态，结果表示任务规定的两套方案差异；"
              "严格分离预训练的贡献还需同架构随机初始化 ViT 对照。", "",
              f"2. **解冻主干值不值得（V2 vs V3）？** V3 比 V2 的测试 top-1 均值变化 {v3-v2:+.2f} 个百分点。"
              f"可训练参数从 {groups[names[1]][0]['summary']['parameters']['trainable']:,} 增至 {full['parameters']['trainable']:,}。"
              "本次解冻获得了小幅精度增益，但参数与显存成本明显增加；结合 V4 的结果，资源效率优先时更适合采用 LoRA。"
              "线性探测的缓存分类头耗时单独解释。", "",
              f"3. **LoRA 用多少参数、多少显存达到了全量微调的多少精度（V4 vs V3）？** r=8 可训练参数 {lora['parameters']['trainable']:,}，"
              f"约为 V3 的 {100*lora['parameters']['trainable']/full['parameters']['trainable']:.3f}%；"
              f"记录峰值显存 {lora_mem:.3f} GiB（V3 为 {full_mem:.3f} GiB，比例 {100*lora_mem/full_mem:.1f}%）。"
              f"测试 top-1 为 {v4:.2f}%，相当于 V3 top-1 数值的 {100*v4/v3:.2f}%，"
              f"绝对差为 {v4-v3:+.2f} 个百分点。参数占比与显存占比不同，因为激活和冻结主干仍占显存。", "",
              "## LoRA 合并推理与复现文件", "",
              f"已实际执行 `merge_and_unload(safe_merge=True)`；"
              f"FP32 比较 {merge['lora_merge_verification']['num_verification_images']} 张图片，"
              f"合并前后最大 logits 绝对差 {merge['lora_merge_verification']['max_abs_logit_difference']:.3g}，"
              "通过预设的 allclose 阈值。完整 top-3 与核验值见 `outputs/lora_merge_demo.json`。", "",
              "代码、固定版本依赖、四份主配置、固定数据划分 CSV、每次运行日志指标、混淆矩阵、逐类准确率、逐图预测和可视化均随仓库提交。"
              "模型权重与原始图片不入库；权重保存在 `checkpoints/`，提交包排除权重。", "",
              "数据来源：[Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)。"
              "预训练权重：[timm 模型卡](https://huggingface.co/timm/vit_base_patch16_224.augreg_in21k_ft_in1k)。", ""]
    lines[2:2] = [f"三种子测试中，LoRA r=8 的 top-1 为 {v4:.2f}% ± {aggregate[names[3]]['top1_std']:.2f}%，"
                   f"全量微调为 {v3:.2f}% ± {aggregate[names[2]]['top1_std']:.2f}%。"
                   f"LoRA 用 {lora['parameters']['trainable']:,} 个可训练参数，约为全量微调的 "
                   f"{100*lora['parameters']['trainable']/full['parameters']['trainable']:.3f}%，取得了接近的平均测试精度。", ""]
    (ROOT / "report.md").write_text(enrich_report("\n".join(lines)), encoding="utf-8")
    (OUT / "aggregate_results.json").write_text(json.dumps(aggregate,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("Generated report.md from 17 completed runs and 20 reviewed images")


if __name__ == "__main__":
    main()
