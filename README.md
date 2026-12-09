# 复现步骤

1. 准备 Linux、Python 3.12、CUDA 12.8 和 NVIDIA GPU（显存至少 24GB）。

2. 克隆仓库并安装依赖：

```bash
git clone https://github.com/Ywei10086/-ViT-.git vision-finetune
cd vision-finetune
python3.12 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

3. 下载数据和预训练权重，执行四组模型各三个种子的训练、消融和测试：

```bash
bash scripts/01_prepare_data.sh
bash scripts/02_run_all.sh
```

4. 生成 Grad-CAM、错分图片和 LoRA 合并推理结果：

```bash
SKIP_REPORT=1 bash scripts/03_finalize.sh
```

5. 记录本次运行环境：

```bash
python - <<'PY'
import importlib.metadata as metadata
import json
import platform
from pathlib import Path
import torch

environment = {
    'python': platform.python_version(),
    'platform': platform.platform(),
    'cuda': torch.version.cuda,
    'device': torch.cuda.get_device_name(0),
    'memory_bytes': torch.cuda.get_device_properties(0).total_memory,
    'packages': {name: metadata.version(name) for name in ('torch', 'torchvision', 'timm', 'peft')},
}
Path('outputs/environment.json').write_text(json.dumps(environment, indent=2), encoding='utf-8')
PY
```

6. 查看 `outputs/visualizations/errors_20_review.png`，在 `outputs/visualizations/errors_20_review.csv` 中逐例填写 `error_type`、`visible_evidence`，将 `review_status` 设为 `reviewed`。然后生成 `report.md`：

```bash
python scripts/build_report.py
```
