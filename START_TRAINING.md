# 启动训练 - 完整指南

## 前置检查

### 1. 环境要求
- Python 3.7+
- PyTorch 1.8+
- CUDA 11.0+
- GPU: 至少8GB显存（推荐RTX 4090 24GB）

### 2. 安装依赖
```bash
cd DBNet.pytorch
pip install -r requirement.txt
```

如果没有requirement.txt，手动安装：
```bash
pip install torch torchvision
pip install opencv-python
pip install pyclipper
pip install shapely
pip install Polygon3
pip install pyyaml
pip install tqdm
pip install addict
```

---

## 快速启动（三条命令）

### 方法1：直接训练（从头开始）

```bash
# 1. 进入项目目录
cd DBNet.pytorch

# 2. 测试模块（可选，确保一切正常）
python test_kalman_simple.py

# 3. 开始训练
python train_kalman.py --config config/icdar2015_resnet18_FPN_DBhead_Kalman.yaml
```

### 方法2：从baseline微调（推荐）

如果你已经有训练好的baseline模型：

```bash
cd DBNet.pytorch

python train_kalman.py \
    --config config/icdar2015_resnet18_FPN_DBhead_Kalman.yaml \
    --resume output/baseline_resnet18/best_model.pth
```

---

## 详细步骤

### 步骤1：准备数据集

确保数据集结构如下：
```
DBNet.pytorch/
└── datasets/
    ├── train/
    │   ├── img_1.jpg
    │   ├── img_1.txt
    │   ├── img_2.jpg
    │   ├── img_2.txt
    │   └── ...
    ├── test/
    │   ├── img_1.jpg
    │   ├── img_1.txt
    │   └── ...
    ├── train.txt  # 列出所有训练图片路径
    └── test.txt   # 列出所有测试图片路径
```

生成train.txt和test.txt：
```bash
cd DBNet.pytorch
bash generate_lists.sh
```

### 步骤2：修改配置（如果需要）

编辑 `config/icdar2015_resnet18_FPN_DBhead_Kalman.yaml`：

```yaml
# 修改数据路径
dataset:
  train:
    dataset:
      args:
        data_path: ['datasets/train']  # 改成你的路径

# 修改batch size（根据显存）
dataset:
  train:
    loader:
      batch_size: 8  # 4090可以用8-16

# 修改保存路径
checkpoint:
  save_dir: output/kalman_resnet18  # 改成你想要的路径
```

### 步骤3：开始训练

**完整命令：**
```bash
python train_kalman.py \
    --config config/icdar2015_resnet18_FPN_DBhead_Kalman.yaml
```

**后台运行（推荐）：**
```bash
nohup python train_kalman.py \
    --config config/icdar2015_resnet18_FPN_DBhead_Kalman.yaml \
    > training.log 2>&1 &
```

**查看日志：**
```bash
tail -f training.log
```

### 步骤4：监控训练

训练过程中会输出：
```
==================================================
STAGE 1: Warm-up + Module 1
==================================================

Epoch 1 [10/1000] Loss: 0.5234 DB: 0.4123 Kalman: 0.1111
Epoch 1 [20/1000] Loss: 0.4987 DB: 0.3956 Kalman: 0.1031
...
Validation Loss: 0.3456
Saved checkpoint: output/kalman_resnet18/checkpoint_epoch_1.pth
```

关键指标：
- **Loss**: 总损失（越低越好）
- **DB**: 原始DB损失
- **Kalman**: 卡尔曼专用损失
- **F1**: 验证集F1分数（目标85%+）

---

## 训练阶段说明

训练分为3个阶段，自动切换：

### 阶段1：预热（Epochs 1-10）
- 训练基础DBNet + 模块1
- 学习率：0.007
- 预期F1提升：+1.1%

### 阶段2：主训练（Epochs 11-25）
- 加入模块2、4、5
- 学习率：0.003
- 预期F1提升：+1.8%

### 阶段3：微调（Epochs 26-35）
- 启用所有模块
- 学习率：0.001
- 预期F1提升：+2.9%

---

## 常见问题

### Q1: 显存不足怎么办？
```yaml
# 修改config文件
dataset:
  train:
    loader:
      batch_size: 4  # 减小batch size
```

### Q2: 训练太慢怎么办？
```bash
# 使用多GPU
CUDA_VISIBLE_DEVICES=0,1 python train_kalman.py \
    --config config/icdar2015_resnet18_FPN_DBhead_Kalman.yaml
```

### Q3: 如何恢复训练？
```bash
python train_kalman.py \
    --config config/icdar2015_resnet18_FPN_DBhead_Kalman.yaml \
    --resume output/kalman_resnet18/checkpoint_epoch_15.pth
```

### Q4: 如何只测试不训练？
```bash
python eval.py \
    --model_path output/kalman_resnet18/best_model.pth \
    --config config/icdar2015_resnet18_FPN_DBhead_Kalman.yaml
```

### Q5: 训练中断了怎么办？
训练会自动保存checkpoint，使用`--resume`恢复即可。

---

## 预期结果

### 训练时间（RTX 4090）
- 每个epoch：约15-20分钟（1000张图）
- 总训练时间：约10-12小时（35 epochs）

### 性能提升
| Epoch | Stage | F1 | 提升 |
|-------|-------|-----|------|
| 0 | Baseline | 82.3% | - |
| 10 | Stage 1 | 83.4% | +1.1% |
| 25 | Stage 2 | 84.4% | +2.1% |
| 35 | Stage 3 | 85.2% | +2.9% |

### 最终模型
- 保存位置：`output/kalman_resnet18/best_model.pth`
- 模型大小：约50MB
- 推理速度：35-38 FPS（4090）

---

## 验证结果

训练完成后，运行评估：

```bash
# 在测试集上评估
python eval.py \
    --model_path output/kalman_resnet18/best_model.pth \
    --config config/icdar2015_resnet18_FPN_DBhead_Kalman.yaml

# 在单张图片上测试
python predict.py \
    --model_path output/kalman_resnet18/best_model.pth \
    --image_path test_image.jpg \
    --output_path result.jpg
```

---

## 完整命令总结

```bash
# ============ 完整训练流程 ============

# 1. 进入目录
cd DBNet.pytorch

# 2. 准备数据
bash generate_lists.sh

# 3. 测试模块（可选）
python test_kalman_simple.py

# 4. 开始训练
python train_kalman.py \
    --config config/icdar2015_resnet18_FPN_DBhead_Kalman.yaml

# 5. 后台运行（推荐）
nohup python train_kalman.py \
    --config config/icdar2015_resnet18_FPN_DBhead_Kalman.yaml \
    > training.log 2>&1 &

# 6. 查看日志
tail -f training.log

# 7. 评估模型
python eval.py \
    --model_path output/kalman_resnet18/best_model.pth \
    --config config/icdar2015_resnet18_FPN_DBhead_Kalman.yaml
```

---

## 高级选项

### 自定义训练参数

```bash
# 修改学习率
python train_kalman.py \
    --config config/icdar2015_resnet18_FPN_DBhead_Kalman.yaml \
    --lr 0.01

# 修改batch size
python train_kalman.py \
    --config config/icdar2015_resnet18_FPN_DBhead_Kalman.yaml \
    --batch_size 16

# 指定GPU
CUDA_VISIBLE_DEVICES=0 python train_kalman.py \
    --config config/icdar2015_resnet18_FPN_DBhead_Kalman.yaml
```

### 只启用部分模块

修改配置文件：
```yaml
train:
  stage1:
    freeze_kalman_modules: [2, 3, 4, 5]  # 只用模块1
  stage2:
    freeze_kalman_modules: [3]           # 用模块1,2,4,5
  stage3:
    freeze_kalman_modules: []            # 用全部
```

---

## 技术支持

如遇问题：
1. 查看 `KALMAN_FILTER_README.md` 详细文档
2. 检查 `training.log` 日志文件
3. 运行 `test_kalman_simple.py` 测试模块

**祝训练顺利！目标F1 85%+ 🚀**
