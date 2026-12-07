# 基于 ViT 的宠物品种分类与参数高效微调实验报告

## 三个核心问题的回答

1. **预训练让精度提高了多少（V1 vs V3）？** V3 的测试 top-1 均值为 93.95%，V1 为 65.17%，相差 28.78 个百分点。该对比同时改变架构和预训练状态，结果表示任务规定的两套方案差异；严格分离预训练的贡献还需同架构随机初始化 ViT 对照。

2. **解冻主干值不值得（V2 vs V3）？** V3 比 V2 的测试 top-1 均值变化 +0.58 个百分点。可训练参数从 28,453 增至 85,827,109。本次解冻获得了小幅精度增益，但参数与显存成本明显增加；结合 V4 的结果，资源效率优先时更适合采用 LoRA。线性探测的缓存分类头耗时单独解释。

3. **LoRA 用多少参数、多少显存达到了全量微调的多少精度（V4 vs V3）？** r=8 可训练参数 323,365，约为 V3 的 0.377%；记录峰值显存 3.661 GiB（V3 为 5.346 GiB，比例 68.5%）。测试 top-1 为 94.01%，相当于 V3 top-1 数值的 100.07%，绝对差为 +0.06 个百分点。参数占比与显存占比不同，因为激活和冻结主干仍占显存。

## 摘要

三种子测试中，LoRA r=8 的 top-1 为 94.01% ± 0.55%，全量微调为 93.95% ± 0.33%。LoRA 用 323,365 个可训练参数，约为全量微调的 0.377%，取得了接近的平均测试精度。

关键词：Vision Transformer；迁移学习；线性探测；LoRA；细粒度分类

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

## 2 数据与实验协议

Oxford-IIIT Pet 包含 12 类猫和 25 类狗，图像具有尺度、姿态与光照差异 [4]。本实验使用全部 37 个品种。官方 trainval 共 3,680 张，按类别分层划分为训练 3,312 张、验证 368 张；官方测试集 3,669 张保持独立。划分种子固定为 42，训练使用 42、43、44 三个种子。按保存的实验清单和执行脚本，先完成主实验与消融训练，再对各最佳验证 checkpoint 统一执行测试。训练代码仅构建训练和验证加载器；测试结果不参与 checkpoint 选择。

图像审计发现损坏文件 0 张，非 RGB 图像 3 张；读取时统一校正 EXIF 方向并转换为 RGB。宽、高的中位数分别为 500、375 像素，宽高比中位数为 1.333。逐图审计见 `outputs/data/image_inventory.csv`。

| 划分 | 图片数 | 猫 | 狗 | 类别数 |
| --- | ---: | ---: | ---: | ---: |
| 训练集 | 3,312 | 1,070 | 2,242 | 37 |
| 验证集 | 368 | 118 | 250 | 37 |
| 测试集 | 3,669 | 1,183 | 2,486 | 37 |

三份 CSV 的图像路径互不重叠。训练集各类为 84～90 张，验证集为 9～10 张；分层划分兼顾了类别覆盖和原始类别数量差异。以下图库每个品种展示四张训练图片。

![各类别的训练、验证、测试图片数](outputs/data/class_counts.png)

![图像尺寸和长宽比分布](outputs/data/image_dimensions.png)

![每类四张训练图片](outputs/data/images_by_class.png)

根据训练图片的外观，预先关注的易混品种组合包括：american_pit_bull_terrier / american_bulldog；staffordshire_bull_terrier / american_pit_bull_terrier；Siamese / Birman；Ragdoll / Birman；Maine_Coon / Persian；British_Shorthair / Russian_Blue；english_cocker_spaniel / english_setter。最终混淆情况以测试混淆矩阵为准。

## 3 模型与训练设置

训练图像使用 RandomResizedCrop(224)、水平翻转和 RandAugment（2 个操作，magnitude=9）；基础增强仅保留前两项，无增强采用与验证集一致的确定性裁剪。归一化均值和标准差由 timm 配置解析，本次均为 (0.5, 0.5, 0.5)，插值为 bicubic。训练 DataLoader 使用 8 个 worker 与 pin_memory，缓存确定性评估张量后评估使用 0 个 worker。

V1 为随机初始化 ResNet-18，SGD、momentum 0.9、学习率 0.1、batch 128、weight decay 5e-4，训练 100 epoch，warmup 5 epoch 后余弦衰减。V2 冻结 ViT 主干，缓存确定性中心裁剪的特征，使用 AdamW、学习率 1e-3 训练分类头 100 epoch；主结果使用 CLS token，另用 seed 42 比较 patch token 平均池化。

V3、V4 训练 15 epoch，batch 64，warmup 1 epoch，label smoothing 0.1、drop path 0.1、weight decay 0.05。V3 主干和分类头学习率分别为 3e-5 和 3e-4；V4 使用 PEFT，对 12 层注意力 qkv 注入 LoRA，分类头可训练，r=8、alpha=16、dropout=0.1、学习率 1e-3。输入尺寸、均值、标准差和插值方式由 timm 预训练配置解析；验证和测试采用 Resize(248)、CenterCrop(224)。

ViT 权重为 `vit_base_patch16_224.augreg_in21k_ft_in1k`，经过 ImageNet-21k 预训练和 ImageNet-1k 微调。正式训练使用 CUDA AMP BF16。每次实验的完整配置与软件环境保存在其输出目录。

运行环境记录的 GPU 型号为 NVIDIA GeForce RTX 4080 SUPER，CUDA 可见显存 31.48 GiB。软件为 Python 3.12.3、PyTorch 2.8.0+cu128、timm 1.0.22、PEFT 0.18.0。资源结果对应本次硬件、batch、AMP 和缓存设置。

## 4 四组主实验结果

下表精度为 3 个训练种子的均值 ± 样本标准差（ddof=1），top-1 使用百分数，Macro-F1 取值为 0～1。显存为三次运行记录到的最大 `torch.cuda.max_memory_allocated()`，单位 GiB；epoch 耗时为训练阶段的平均值，不含验证、权重保存及初始化。

| 模型 | 可训练参数量 | 峰值显存 GiB | 训练 epoch 秒 | 测试 top-1 % | 测试 Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 ResNet-18 从零训练 | 11,195,493 | 1.702 | 4.62 | 65.17 ± 1.53 | 0.6457 ± 0.0165 |
| V2 ViT-B/16 线性探测 | 28,453 | 0.712 | 0.10 | 93.37 ± 0.35 | 0.9326 ± 0.0039 |
| V3 ViT-B/16 全量微调 | 85,827,109 | 5.346 | 12.61 | 93.95 ± 0.33 | 0.9382 ± 0.0034 |
| V4 ViT-B/16 LoRA r=8 | 323,365 | 3.661 | 11.05 | 94.01 ± 0.55 | 0.9388 ± 0.0057 |

![四组测试 top-1 均值与样本标准差，三个训练种子](outputs/report_assets/test_accuracy_three_seeds.png)

V2 的 epoch 只训练缓存特征上的线性分类头，不能将该时间直接理解为完整图像训练或推理时间。其显存统一计入首次冷启动特征提取的真实峰值，缓存保存这一记录；后续种子命中缓存时不重新提取。seed 42 冷提取训练、验证特征分别耗时 23.00、2.46 秒，分类头训练峰值显存为 0.064 GiB。完整成本和缓存命中情况见各运行 `summary.json`。猫狗大类错误由品种 top-1 预测映射到物种后统计。

| 模型 | 测试 top-5 %（均值±std） | 猫狗大类错误率 %（均值±std） | 训练样本/秒（V2 为缓存特征） | 数据等待占比 % |
| --- | ---: | ---: | ---: | ---: |
| V1 ResNet-18 从零训练 | 91.65 ± 0.15 | 5.33 ± 0.38 | 719.2 | 61.7 |
| V2 ViT-B/16 线性探测 | 99.71 ± 0.07 | 0.11 ± 0.05 | 34127.2 | 35.2 |
| V3 ViT-B/16 全量微调 | 99.78 ± 0.03 | 0.10 ± 0.08 | 262.7 | 9.4 |
| V4 ViT-B/16 LoRA r=8 | 99.81 ± 0.09 | 0.12 ± 0.04 | 300.2 | 10.4 |

训练缓存已解码 RGB 图像并保留在线随机增强，评估缓存固定预处理张量。工程基准中，V1 训练吞吐由 563.4 提高到 680.3 张/秒；验证耗时由 1.345 降到 0.132 秒。相同初始权重和种子训练一轮后，缓存前后全部模型状态逐位一致。冷缓存构建时间独立记录在各运行的 `data_preparation.json`，不计入 epoch 耗时。小型 ResNet 的在线增强仍占据较多数据等待时间，不能宣称 GPU 全程处于计算饱和。

## 5 训练、验证曲线与泛化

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

### 三个种子的验证轨迹

![四组各三个种子的验证 top-1 曲线；V1 纵轴为 0～100%，其余为 75～100%，曲线未平滑](outputs/report_assets/validation_all_seeds.png)

同组不同种子的曲线反映了训练随机性，主实验统计始终使用各运行的最佳验证 checkpoint 对应的测试结果。曲线面板采用不同纵轴范围，比较波动时需结合坐标刻度。

## 6 消融实验

### 6.1 数据增强

V3、seed 42，训练预算及其他配置一致。验证集用于模型选择，测试值为全部训练固定后的最终评估。

| 增强 | 最佳验证 top-1 % | 测试 top-1 % | 测试 Macro-F1 |
| --- | ---: | ---: | ---: |
| 无增强 | 95.65 | 93.51 | 0.9341 |
| 基础增强：随机裁剪与水平翻转 | 96.20 | 93.38 | 0.9326 |
| 基础增强 + RandAugment | 95.38 | 94.17 | 0.9403 |

本次 seed 42 中，RandAugment 的最终测试 top-1 比无增强高 0.65 个百分点，比基础增强高 0.79 个百分点。消融结果为单种子记录。

### 6.2 LoRA 的秩与缩放

固定 seed 42。alpha=16 保持不变，因此 r 变化时缩放 alpha/r 也随之改变。

| r | 可训练参数量 | 峰值显存 GiB | 最佳验证 top-1 % | 测试 top-1 % |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 175,909 | 3.658 | 95.65 | 94.09 |
| 8 | 323,365 | 3.661 | 95.38 | 93.81 |
| 16 | 618,277 | 3.667 | 95.11 | 93.65 |

该种子下，增加 r 未带来测试精度的单调提升；可训练参数明显增加，而峰值显存变化很小。这说明可训练参数量与峰值显存并不按相同比例变化。

### 6.3 线性探测特征池化

| seed 42 特征 | 最佳验证 top-1 % | 测试 top-1 % |
| --- | ---: | ---: |
| CLS token | 95.65 | 93.35 |
| patch token 平均值（排除 CLS） | 95.65 | 93.27 |

## 7 注意区域和错误分析

![四组模型的每类测试准确率，seed 42；单元格为四舍五入的百分数](outputs/report_assets/per_class_accuracy_seed42.png)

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

Grad-CAM 利用目标类别的梯度对特征通道加权，得到与该类别相关的粗粒度空间响应 [5]。以下 10 张测试图片使用相同图像、相同真实类别目标，比较 V1 和 V3 的 Grad-CAM。ViT 使用最后一个 block 的 norm1 patch token，避免末端 patch 梯度退化。Grad-CAM 展示局部敏感区域，不能单独证明因果机制。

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


## 8 LoRA 合并推理与复现

已实际执行 `merge_and_unload(safe_merge=True)`；FP32 比较 8 张图片，合并前后最大 logits 绝对差 5.25e-06，通过预设的 allclose 阈值。完整 top-3 与核验值见 `outputs/lora_merge_demo.json`。

代码、固定版本依赖、四份主配置、固定数据划分 CSV、每次运行日志指标、混淆矩阵、逐类准确率、逐图预测和可视化均随仓库提交。模型权重与原始图片不入库；权重保存在 `checkpoints/`，提交包排除权重。

### 8.1 合并后的 top-3 推理示例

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

## 附录：主实验逐种子结果

| 方法与种子 | 最佳轮次 | 验证 top-1 % | 测试 top-1 % | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| V1 seed 42 | 94 | 75.82 | 66.37 | 0.6586 |
| V1 seed 43 | 89 | 73.64 | 63.45 | 0.6271 |
| V1 seed 44 | 98 | 75.27 | 65.69 | 0.6515 |
| V2 seed 42 | 20 | 95.65 | 93.35 | 0.9324 |
| V2 seed 43 | 6 | 95.92 | 93.02 | 0.9288 |
| V2 seed 44 | 31 | 95.65 | 93.73 | 0.9366 |
| V3 seed 42 | 11 | 95.38 | 94.17 | 0.9403 |
| V3 seed 43 | 8 | 96.74 | 93.57 | 0.9343 |
| V3 seed 44 | 13 | 95.11 | 94.11 | 0.9400 |
| V4 seed 42 | 8 | 95.38 | 93.81 | 0.9366 |
| V4 seed 43 | 10 | 96.47 | 93.59 | 0.9344 |
| V4 seed 44 | 9 | 95.38 | 94.63 | 0.9453 |

## 参考文献与来源

[1] Dosovitskiy, Alexey, et al. “An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.” ICLR, 2021. https://arxiv.org/abs/2010.11929

[2] timm. “Model card for vit_base_patch16_224.augreg_in21k_ft_in1k.” Hugging Face. https://huggingface.co/timm/vit_base_patch16_224.augreg_in21k_ft_in1k

[3] Hu, Edward J., et al. “LoRA: Low-Rank Adaptation of Large Language Models.” arXiv:2106.09685, 2021. https://arxiv.org/abs/2106.09685

[4] Parkhi, Omkar M., et al. “Cats and Dogs.” CVPR, 2012. Oxford-IIIT Pet 数据集官方页面：https://www.robots.ox.ac.uk/~vgg/data/pets/

[5] Selvaraju, Ramprasaath R., et al. “Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.” IJCV, 2019. https://arxiv.org/abs/1610.02391

本报告的实验数值均来自本项目保存的实际运行产物。文献用于说明方法和数据来源；17 组运行的结果不是文献中的指标。来源页面核对日期为 2026 年 12 月 7 日。
