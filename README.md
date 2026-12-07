# Oxford-IIIT Pet 视觉模型微调

本项目完成 37 类猫狗品种分类，比较随机初始化 ResNet-18、ViT-B/16 线性探测、ViT-B/16 全量微调和 ViT-B/16 LoRA 微调。

## 环境

正式实验使用 Linux、Python 3.12、PyTorch 2.8.0 CUDA 12.8，单张 32GB RTX 4080 SUPER vGPU。依赖版本见 `requirements.txt`。

```bash
export PATH="/root/miniconda3/bin:$PATH"  # 本次 AutoDL 镜像的 Python 路径
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
bash scripts/01_prepare_data.sh
bash scripts/02_run_all.sh
bash scripts/03_finalize.sh
```

所有命令在项目根目录执行，一键链路使用上述默认目录。数据下载至 `data/`，模型权重保存于 `checkpoints/`；这两个目录均不入库。数据划分 CSV、代码、配置、指标、图表和报告入库。

## 实验协议

固定数据划分随机种子 42，从官方 trainval 的 3,680 张图片中分层抽取 368 张作为验证集，其余 3,312 张训练，官方 3,669 张测试图片保持独立。训练种子为 42、43、44，三次运行共享同一套 CSV。

主实验为 V1～V4 各三个训练种子。增强消融固定为 V3、seed 42，对比无增强、基础增强和基础增强加 RandAugment；LoRA 消融固定为 seed 42、r=4/8/16；V2 另比较 CLS 与 patch token 平均池化。r=8、RandAugment、CLS 的对应运行复用主实验，避免重复训练。

各运行只根据验证集 top-1 选择最佳 checkpoint。所有预先规定的训练结束后，再统一评估测试集；不依据测试成绩调整配置。每轮记录训练及验证损失、准确率、耗时、吞吐和峰值显存；精度报告使用三个种子的样本标准差（ddof=1）。`03_finalize.sh` 生成可视化和合并推理证明，保留同一错分图片的既有目视评图记录；全新实验的二十张错分图片需要先在 `outputs/visualizations/errors_20_review.csv` 中完成目视复核，随后运行 `python scripts/build_report.py`。

V1 使用随机初始化 ResNet-18；V2～V4 使用 `vit_base_patch16_224.augreg_in21k_ft_in1k`，该权重经过 ImageNet-21k 预训练和 ImageNet-1k 微调。V1 与 V3 的差异同时包含模型架构和预训练，报告会按这一比较范围解释结果。

训练使用 AMP（默认 BF16）、固定随机种子，并保存模型、优化器、随机状态等断点。GPU 具体调度及底层算子可能影响跨硬件的位级一致性。中断后重新运行相同训练命令即可恢复；完整完成且配置匹配的运行将跳过。

Linux 正式实验在内存中缓存解码后的 RGB 训练图像，在线随机增强保持不变；验证和测试缓存确定性预处理张量。缓存构建耗时与内存单独记录在 `data_preparation.json`，不计入训练 epoch 耗时。此设置利用当前实例的 62GB 内存；内存较小的环境可在配置中关闭 `memory_cache`。工程基准和缓存前后训练结果一致性证据见 `outputs/verification/input_benchmark.json`。

## 评估、可视化和推理

`outputs/` 保存每次运行的配置、曲线记录、测试指标、逐图片预测和混淆矩阵。`report.md` 汇总实际完成的结果。

可视化和推理命令以脚本的 `--help` 为准：

```bash
python -m src.train --help
python -m src.evaluate --help
python -m src.visualize --help
python -m src.predict --help
python scripts/build_report.py
```

V4 推理脚本实际执行 PEFT `merge_and_unload()`，核验合并前后 logits 一致后输出 top-3 类别和置信度。置信度为 softmax 分数，未进行概率校准。

```bash
python -m src.predict /path/to/image_or_folder \
  --checkpoint checkpoints/v4_lora_r8_seed42/best.pt \
  --device cuda --output outputs/prediction.json
```

本地工作区另有固定 seed 42 的四组最佳权重备份，位于 `checkpoints/`，已按测试记录核对 SHA-256；Git 仓库与提交压缩包均排除这些权重。

## 数据与模型来源

- [Oxford-IIIT Pet 官方页面](https://www.robots.ox.ac.uk/~vgg/data/pets/)
- [ViT 预训练模型卡](https://huggingface.co/timm/vit_base_patch16_224.augreg_in21k_ft_in1k)

原始数据及模型权重遵循其来源的许可，仓库仅提交可复现代码、划分和实验结果。
