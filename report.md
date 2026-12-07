# Oxford-IIIT Pet 视觉模型微调实验报告

三种子测试中，LoRA r=8 的 top-1 为 94.01% ± 0.55%，全量微调为 93.95% ± 0.33%。LoRA 用 323,365 个可训练参数，约为全量微调的 0.377%，取得了接近的平均测试精度。

## 数据与实验协议

使用 Oxford-IIIT Pet 的 37 个品种。官方 trainval 共 3,680 张，按类别分层划分为训练 3,312 张、验证 368 张；官方测试集 3,669 张保持独立。划分种子固定为 42，训练使用 42、43、44 三个种子。所有训练和消融配置预先固定，按验证集 top-1 选择最佳权重，待全部训练结束后统一评估测试集，不根据测试结果改动配置。

图像审计发现损坏文件 0 张，非 RGB 图像 3 张；读取时统一校正 EXIF 方向并转换为 RGB。宽、高的中位数分别为 500、375 像素，宽高比中位数为 1.333。逐图审计见 `outputs/data/image_inventory.csv`。

![各类别的训练、验证、测试图片数](outputs/data/class_counts.png)

![图像尺寸和长宽比分布](outputs/data/image_dimensions.png)

![每类四张训练图片](outputs/data/images_by_class.png)

根据训练图片的外观，预先关注的易混品种组合包括：american_pit_bull_terrier / american_bulldog；staffordshire_bull_terrier / american_pit_bull_terrier；Siamese / Birman；Ragdoll / Birman；Maine_Coon / Persian；British_Shorthair / Russian_Blue；english_cocker_spaniel / english_setter。最终混淆情况以测试混淆矩阵为准。

## 模型与训练设置

V1 为随机初始化 ResNet-18，SGD、momentum 0.9、学习率 0.1、batch 128、weight decay 5e-4，训练 100 epoch，warmup 5 epoch 后余弦衰减。V2 冻结 ViT 主干，缓存确定性中心裁剪的特征，使用 AdamW、学习率 1e-3 训练分类头 100 epoch；主结果使用 CLS token，另用 seed 42 比较 patch token 平均池化。

V3、V4 训练 15 epoch，batch 64，warmup 1 epoch，label smoothing 0.1、drop path 0.1、weight decay 0.05。V3 主干和分类头学习率分别为 3e-5 和 3e-4；V4 使用 PEFT，对 12 层注意力 qkv 注入 LoRA，分类头可训练，r=8、alpha=16、dropout=0.1、学习率 1e-3。输入尺寸、均值、标准差和插值方式由 timm 预训练配置解析；验证和测试采用 Resize(248)、CenterCrop(224)。

ViT 权重为 `vit_base_patch16_224.augreg_in21k_ft_in1k`，经过 ImageNet-21k 预训练和 ImageNet-1k 微调。正式训练使用 CUDA AMP BF16。每次实验的完整配置与软件环境保存在其输出目录。

硬件为 NVIDIA GeForce RTX 4080 SUPER vGPU，CUDA 可见显存 31.48 GiB。软件为 Python 3.12.3、PyTorch 2.8.0+cu128、timm 1.0.22、PEFT 0.18.0。资源结果对应本次硬件、batch、AMP 和缓存设置。

## 四组主实验结果

下表精度为 3 个训练种子的均值 ± 样本标准差（ddof=1），top-1 使用百分数，Macro-F1 取值为 0～1。显存为三次运行记录到的最大 `torch.cuda.max_memory_allocated()`，单位 GiB；epoch 耗时为训练阶段的平均值，不含验证、权重保存及初始化。

| 模型 | 可训练参数量 | 峰值显存 GiB | 训练 epoch 秒 | 测试 top-1 % | 测试 Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 ResNet-18 从零训练 | 11,195,493 | 1.702 | 4.62 | 65.17 ± 1.53 | 0.6457 ± 0.0165 |
| V2 ViT-B/16 线性探测 | 28,453 | 0.712 | 0.10 | 93.37 ± 0.35 | 0.9326 ± 0.0039 |
| V3 ViT-B/16 全量微调 | 85,827,109 | 5.346 | 12.61 | 93.95 ± 0.33 | 0.9382 ± 0.0034 |
| V4 ViT-B/16 LoRA r=8 | 323,365 | 3.661 | 11.05 | 94.01 ± 0.55 | 0.9388 ± 0.0057 |

V2 的 epoch 只训练缓存特征上的线性分类头，不能将该时间直接理解为完整图像训练或推理时间。其显存统一计入首次冷启动特征提取的真实峰值，缓存保存这一记录；后续种子命中缓存时不重新提取。seed 42 冷提取训练、验证特征分别耗时 23.00、2.46 秒，分类头训练峰值显存为 0.064 GiB。完整成本和缓存命中情况见各运行 `summary.json`。猫狗大类错误由品种 top-1 预测映射到物种后统计。

| 模型 | 测试 top-5 %（均值±std） | 猫狗大类错误率 %（均值±std） | 训练样本/秒（V2 为缓存特征） | 数据等待占比 % |
| --- | ---: | ---: | ---: | ---: |
| V1 ResNet-18 从零训练 | 91.65 ± 0.15 | 5.33 ± 0.38 | 719.2 | 61.7 |
| V2 ViT-B/16 线性探测 | 99.71 ± 0.07 | 0.11 ± 0.05 | 34127.2 | 35.2 |
| V3 ViT-B/16 全量微调 | 99.78 ± 0.03 | 0.10 ± 0.08 | 262.7 | 9.4 |
| V4 ViT-B/16 LoRA r=8 | 99.81 ± 0.09 | 0.12 ± 0.04 | 300.2 | 10.4 |

训练缓存已解码 RGB 图像并保留在线随机增强，评估缓存固定预处理张量。工程基准中，V1 训练吞吐由 563.4 提高到 680.3 张/秒；验证耗时由 1.345 降到 0.132 秒。相同初始权重和种子训练一轮后，缓存前后全部模型状态逐位一致。冷缓存构建时间独立记录在各运行的 `data_preparation.json`，不计入 epoch 耗时。小型 ResNet 的在线增强仍占据较多数据等待时间，不能宣称 GPU 全程处于计算饱和。

## 训练、验证曲线与泛化

### V1 ResNet-18 从零训练

![seed42 训练与验证曲线](outputs/v1_scratch_seed42/curves.png)

seed 42 的最佳验证 top-1 为 75.82%，出现在第 94 轮；该轮训练 top-1 为 76.66%。训练和验证准确率差为 0.85 个百分点。同一 checkpoint 的最终测试 top-1 为 66.37%，与最佳验证值相差 -9.45 个百分点。训练准确率在在线增强图像上计算，验证准确率在固定中心裁剪图像上计算。

末五轮训练与验证准确率的平均差为 1.68 个百分点，末轮验证准确率比最佳轮低 1.09 个百分点。该轨迹未显示严重的后期验证退化；仍采用最佳验证轮，以控制有限训练样本上的泛化误差。

其他种子曲线：[seed 43](outputs/v1_scratch_seed43/curves.png)、[seed 44](outputs/v1_scratch_seed44/curves.png)。

### V2 ViT-B/16 线性探测

![seed42 训练与验证曲线](outputs/v2_linear_cls_seed42/curves.png)

seed 42 的最佳验证 top-1 为 95.65%，出现在第 20 轮；该轮训练 top-1 为 100.00%。训练和验证准确率差为 4.35 个百分点。同一 checkpoint 的最终测试 top-1 为 93.35%，与最佳验证值相差 -2.30 个百分点。V2 的训练与验证指标在固定中心裁剪提取的缓存特征上计算，主干不更新。

末五轮训练与验证准确率的平均差为 4.35 个百分点，末轮验证准确率比最佳轮低 0.00 个百分点。该轨迹未显示严重的后期验证退化；仍采用最佳验证轮，以控制有限训练样本上的泛化误差。

其他种子曲线：[seed 43](outputs/v2_linear_cls_seed43/curves.png)、[seed 44](outputs/v2_linear_cls_seed44/curves.png)。

### V3 ViT-B/16 全量微调

![seed42 训练与验证曲线](outputs/v3_full_seed42/curves.png)

seed 42 的最佳验证 top-1 为 95.38%，出现在第 11 轮；该轮训练 top-1 为 92.42%。训练和验证准确率差为 -2.96 个百分点。同一 checkpoint 的最终测试 top-1 为 94.17%，与最佳验证值相差 -1.21 个百分点。训练准确率在在线增强图像上计算，验证准确率在固定中心裁剪图像上计算。训练损失含 label smoothing，验证损失不含，两者数值不能直接用于衡量过拟合。

末五轮训练与验证准确率的平均差为 -2.51 个百分点，末轮验证准确率比最佳轮低 0.82 个百分点。该轨迹未显示严重的后期验证退化；仍采用最佳验证轮，以控制有限训练样本上的泛化误差。

其他种子曲线：[seed 43](outputs/v3_full_seed43/curves.png)、[seed 44](outputs/v3_full_seed44/curves.png)。

### V4 ViT-B/16 LoRA r=8

![seed42 训练与验证曲线](outputs/v4_lora_r8_seed42/curves.png)

seed 42 的最佳验证 top-1 为 95.38%，出现在第 8 轮；该轮训练 top-1 为 88.56%。训练和验证准确率差为 -6.82 个百分点。同一 checkpoint 的最终测试 top-1 为 93.81%，与最佳验证值相差 -1.57 个百分点。训练准确率在在线增强图像上计算，验证准确率在固定中心裁剪图像上计算。训练损失含 label smoothing，验证损失不含，两者数值不能直接用于衡量过拟合。

末五轮训练与验证准确率的平均差为 -3.75 个百分点，末轮验证准确率比最佳轮低 0.54 个百分点。该轨迹未显示严重的后期验证退化；仍采用最佳验证轮，以控制有限训练样本上的泛化误差。

其他种子曲线：[seed 43](outputs/v4_lora_r8_seed43/curves.png)、[seed 44](outputs/v4_lora_r8_seed44/curves.png)。

## 增强消融

V3、seed 42，训练预算及其他配置一致。验证集用于模型选择，测试值为全部训练固定后的最终评估。

| 增强 | 最佳验证 top-1 % | 测试 top-1 % | 测试 Macro-F1 |
| --- | ---: | ---: | ---: |
| 无增强 | 95.65 | 93.51 | 0.9341 |
| 基础增强：随机裁剪与水平翻转 | 96.20 | 93.38 | 0.9326 |
| 基础增强 + RandAugment | 95.38 | 94.17 | 0.9403 |

本次 seed 42 中，RandAugment 的最终测试 top-1 比无增强高 0.65 个百分点，比基础增强高 0.79 个百分点。消融结果为单种子记录。

## LoRA 秩消融

固定 seed 42。alpha=16 保持不变，因此 r 变化时缩放 alpha/r 也随之改变。

| r | 可训练参数量 | 峰值显存 GiB | 最佳验证 top-1 % | 测试 top-1 % |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 175,909 | 3.658 | 95.65 | 94.09 |
| 8 | 323,365 | 3.661 | 95.38 | 93.81 |
| 16 | 618,277 | 3.667 | 95.11 | 93.65 |

该种子下，增加 r 未带来测试精度的单调提升；可训练参数明显增加，而峰值显存变化很小。这说明可训练参数量与峰值显存并不按相同比例变化。

## 线性探测特征比较

| seed 42 特征 | 最佳验证 top-1 % | 测试 top-1 % |
| --- | ---: | ---: |
| CLS token | 95.65 | 93.35 |
| patch token 平均值（排除 CLS） | 95.65 | 93.27 |

## 注意区域和错误分析

![V3 seed42 测试混淆矩阵](outputs/v3_full_seed42/confusion_matrix.png)

以下为该次测试中数量最多的定向品种混淆（真实类别 → 预测类别）。

| 真实品种 | 预测品种 | 错分数 |
| --- | --- | ---: |
| american_pit_bull_terrier | staffordshire_bull_terrier | 28 |
| Egyptian_Mau | Bengal | 14 |
| Ragdoll | Birman | 13 |
| staffordshire_bull_terrier | american_bulldog | 12 |
| american_pit_bull_terrier | american_bulldog | 12 |
| Birman | Ragdoll | 9 |
| staffordshire_bull_terrier | american_pit_bull_terrier | 8 |
| boxer | american_bulldog | 6 |
| Russian_Blue | Bombay | 6 |
| basset_hound | beagle | 5 |

以下 10 张测试图片使用相同图像、相同真实类别目标，比较 V1 和 V3 的 Grad-CAM。ViT 使用最后一个 block 的 norm1 patch token，避免末端 patch 梯度退化。Grad-CAM 展示局部敏感区域，不能单独证明因果机制。

![V1 与 V3 各十张 Grad-CAM](outputs/visualizations/gradcam_comparison_10.png)

第 3 例中 V1 预测正确、V3 错误，二者热区仍都落在犬体附近；第 8 例中二者均正确，V3 的响应更广地覆盖头胸与四肢。热点位置和覆盖范围有助于观察模型敏感区域，不能直接替代分类指标。

归因图使用 FP32 前向和反向，最终测试使用 AMP BF16；图中编号 5 的 V3 类别预测与 BF16 记录不同。图内预测取 FP32 值，结果表保留最终 BF16 测试统计。

![二十张错分图片](outputs/visualizations/errors_20_review.png)

从 V3 seed 42 的错分图片中按置信度排序，优先覆盖不同真实类别，选取至少 20 张逐一目视复核。这组案例用于归纳失败情形，不代表全部错误的随机样本。

| 编号 | 真实品种 → 预测品种 | 错误类型 | 可见证据 |
| ---: | --- | --- | --- |
| 1 | boxer → american_bulldog | 姿态与视角 | 犬只侧躺，头部横倒且双眼闭合，面部褶皱与宽短口鼻占据主要可见区域。 |
| 2 | staffordshire_bull_terrier → american_bulldog | 相似品种外观 | 犬只为白色宽头和短口鼻，身上有深色斑块，胸肩较厚实，垂耳贴近头部。 |
| 3 | american_pit_bull_terrier → staffordshire_bull_terrier | 相似品种外观 | 近景突出宽头、折耳、短毛和深浅相间的虎斑纹，身体大部未呈现在画面中。 |
| 4 | basset_hound → beagle | 相似品种外观 | 犬只呈棕色头部、白色鼻梁与胸前和深色背部，长垂耳贴在脸颊两侧。 |
| 5 | Abyssinian → Bengal | 姿态与视角 | 猫仰躺在地面，头部倒置、前爪抬起，身体上部靠近纸盒且部分位于画面外。 |
| 6 | Russian_Blue → Abyssinian | 色彩或光照受限 | 图像较窄，头部及胸前毛色在高亮处接近浅白，躯干存在明显亮暗差，细部毛发纹理有限。 |
| 7 | american_bulldog → boxer | 相似品种外观 | 犬只坐姿正面偏侧，虎斑短毛、黑色宽短口鼻、白色胸前和白色前腿均清楚可见。 |
| 8 | miniature_pinscher → chihuahua | 主体局部或遮挡 | 画面近距离呈现头部与前胸，一侧耳尖越过上边缘，红色玩具贴近口鼻，身体大部在画面外。 |
| 9 | Birman → Siamese | 相似品种外观 | 猫具有蓝眼、深色面罩与耳朵、浅色躯干，蜷卧于纸箱内，白色足端仅局部露出。 |
| 10 | saint_bernard → japanese_chin | 相似品种外观 | 犬只可见圆眼、较短口鼻、耳缘长毛和浅棕躯干，照片边缘覆盖黑色圆形遮罩。 |
| 11 | Ragdoll → Birman | 相似品种外观 | 浅色长毛、深色面罩与耳部、蓝眼睛同时出现；画面主要呈现头胸，布偶猫与伯曼猫的外观线索接近。 |
| 12 | Sphynx → chihuahua | 姿态与视角 | 猫被手托成直立姿态，四肢伸展，部分躯干被手遮住；大耳、少毛皮肤和面部轮廓非常突出。 |
| 13 | Egyptian_Mau → Bengal | 相似品种外观 | 躯干与腹侧有密集斑点，猫直立伸向台面，面部仅见侧脸；斑点纹理是两种猫共有的明显线索。 |
| 14 | Persian → Maine_Coon | 相似品种外观 | 灰色长毛、厚颈毛与额头条纹明显，耳部直立；头胸近景中长毛猫的轮廓相近。 |
| 15 | British_Shorthair → Ragdoll | 相似品种外观 | 灰白双色毛、白色口鼻和胸部占据主要区域；抬头近景未完整展示身体及毛长分布。 |
| 16 | chihuahua → miniature_pinscher | 相似品种外观 | 黑褐短毛、直立尖耳、细长前肢和眼上褐色斑块清晰；这些外观在小型犬之间容易重叠。 |
| 17 | Siamese → Birman | 色彩或光照受限 | 窗外强光使背景大面积发白、脸部偏暗；浅色长毛与深色面罩并存，脸部细节对比受限。 |
| 18 | beagle → german_shorthaired | 色彩或光照受限 | 画面呈黑白色调，毛色差异线索弱；侧脸垂耳、较长口鼻明显，颈巾遮住部分胸部。 |
| 19 | Maine_Coon → Bengal | 分辨率不足 | 面部和毛发边缘较模糊，侧身虎斑纹及颈部饰物突出，细小耳毛与毛长线索难以分辨。 |
| 20 | great_pyrenees → saint_bernard | 姿态与视角 | 犬伏卧且头贴地，四肢和身体比例被卧姿及长毛部分遮住；白色长毛与棕色面罩明显。 |

按每例的主要可见挑战归类：相似品种外观 11 例；姿态与视角 4 例；色彩或光照受限 3 例；主体局部或遮挡 1 例；分辨率不足 1 例。其中猫狗跨物种错判 1 例。这些数量描述所选的二十例，不用于估计全部测试错误的类型比例。


## 三个问题的回答

1. **V1 与 V3 相差多少？** V3 的测试 top-1 均值为 93.95%，V1 为 65.17%，相差 28.78 个百分点。该对比同时改变架构和预训练状态，结果表示任务规定的两套方案差异；严格分离预训练的贡献还需同架构随机初始化 ViT 对照。

2. **解冻主干是否值得？** V3 比 V2 的测试 top-1 均值变化 +0.58 个百分点。可训练参数从 28,453 增至 85,827,109。本次解冻获得了小幅精度增益，但参数与显存成本明显增加；结合 V4 的结果，资源效率优先时更适合采用 LoRA。线性探测的缓存分类头耗时单独解释。

3. **LoRA 用多少资源达到多少精度？** r=8 可训练参数 323,365，约为 V3 的 0.377%；记录峰值显存 3.661 GiB（V3 为 5.346 GiB，比例 68.5%）。测试 top-1 为 94.01%，相当于 V3 top-1 数值的 100.07%，绝对差为 +0.06 个百分点。参数占比与显存占比不同，因为激活和冻结主干仍占显存。

## LoRA 合并推理与复现文件

已实际执行 `merge_and_unload(safe_merge=True)`；FP32 比较 8 张图片，合并前后最大 logits 绝对差 5.25e-06，通过预设的 allclose 阈值。完整 top-3 与核验值见 `outputs/lora_merge_demo.json`。

代码、固定版本依赖、四份主配置、固定数据划分 CSV、每次运行日志指标、混淆矩阵、逐类准确率、逐图预测和可视化均随仓库提交。模型权重与原始图片不入库；权重保存在 `checkpoints/`，提交包排除权重。

数据来源：[Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)。预训练权重：[timm 模型卡](https://huggingface.co/timm/vit_base_patch16_224.augreg_in21k_ft_in1k)。
