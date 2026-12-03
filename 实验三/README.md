# CIFAR-10 图像分类实验提交

本目录对应 30 轮对照实验。八组模型在同一份验证集上比较，G4 的最终成绩使用官方测试集评估。

## 文件说明

| 位置 | 内容 |
|---|---|
| `experiment.py` | 八组模型的训练、评估、混淆矩阵及 Grad-CAM 绘图代码 |
| `runs/<组名>/best.pt` | 该组验证准确率最高的权重，同分时取验证交叉熵较低者 |
| `runs/<组名>/history.csv` | 30 轮训练和验证的损失、准确率、学习率与耗时。准确率以 0 到 1 记录 |
| `runs/<组名>/val_confusion_matrix.png` | 该组最佳权重在 5,000 张验证图上的混淆矩阵，每类 500 张 |
| `final_test/G4_test_confusion_matrix.png` | G4 第 30 轮权重在 10,000 张官方测试图上的混淆矩阵，每类 1,000 张 |

九张矩阵图中，行是真实类别，列是预测类别，每格数字都是图像张数。对角线之和除以样本总数即总体准确率。

## 实验与成绩

原始图像为 32×32，网络输入为 224×224。固定种子 42，按类别划分 45,000 张训练图和 5,000 张验证图。训练使用 AdamW、批大小 32、主干学习率 0.0001、分类头学习率 0.001，权重衰减为 0.0001。

| 组别 | 训练设置 | 验证正确数 / 5,000 | 验证准确率 |
|---|---|---:|---:|---:|
| R0 | 三层 CNN，随机初始化  | 3,118 | 62.36% |
| R1 | ResNet-18，随机初始化  | 4,108 | 82.16% |
| P0 | ImageNet 预训练 ResNet-18，冻结主干，只训练分类头  | 4,426 | 88.52% |
| G0 | 同一预训练主干，全网络微调 | 4,727 | 94.54% |
| G1 | 在 G0 配置上加入水平翻转  | 4,756 | 95.12% |
| G2 | 在翻转前补边 4 像素，随机裁回 32×32  | 4,781 | 95.62% |
| G3 | 在 G2 配置上使用余弦学习率衰减 | 4,850 | 97.00% |
| G4 | 在 G3 配置上加入标签平滑（0.05） | 4,854 | 97.08% |

**G4 官方测试准确率为 96.85%（9,685 / 10,000）。** 验证矩阵与测试矩阵均由同一个 `runs/G4/best.pt` 生成。

## 运行

在本目录下执行。原实验环境为 Python 3.11.9、PyTorch 2.6.0、torchvision 0.21.0、CUDA 12.4。首次使用可安装对应依赖。

```shell
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install numpy==2.4.6 matplotlib==3.11.2
```

**使用随附权重复核全部结果**

```shell
python experiment.py report --plots
```

程序优先使用 GPU，也支持 CPU 评估。首次运行会自动下载 CIFAR-10，已有数据可用 `--data` 指向含 `cifar-10-batches-py` 的目录。复核生成的九张矩阵、指标汇总及曲线与 Grad-CAM 对照图另存至 `evaluation/`。

**从头训练（需要 NVIDIA GPU）**

```shell
python experiment.py train --runs runs_new
```

首次训练预训练组时会下载 ImageNet 权重。只训练一组可追加 `--groups G4`。若已完成八组新训练，可运行 `python experiment.py report --plots --runs runs_new --output evaluation_new` 评估新权重。

